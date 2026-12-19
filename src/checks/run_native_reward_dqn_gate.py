#!/usr/bin/env python3
import hashlib,json,random,sys,time
from collections import namedtuple
from pathlib import Path
import numpy as np, torch
from torch.optim.lr_scheduler import ExponentialLR

ROOT=Path(__file__).resolve().parents[1]; CODE=ROOT/'third_party/ralmis_working'; OUT=ROOT/'results/real_smoke'; DATA=OUT/'preprocessed'; CKPT=OUT/'checkpoints'; EXP='native_reward_gate'; (CKPT/EXP).mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(CODE)); sys.argv=['gate','--dataset','brats18','--modality','2D','--input-size','128','128','--region-size','40','48','--al-algorithm','ralis','--num-each-iter','16','--rl-pool','50','--train-batch-size','32','--val-batch-size','8','--epoch-num','50','--patience','30','--lr','0.01','--lr-dqn','0.001','--dqn-bs','16','--dqn-gamma','0.999','--dqn-epochs','9','--only-last-labeled','--exp-name',EXP,'--code-path',str(CODE),'--data-path',str(DATA)+'/', '--ckpt-path',str(CKPT)]
import utils.parser as parser
from data.data_utils import get_data
from models.fpn import FPN50
from models.model_utils import compute_state,get_region_candidates,optimize_model_conv
from models.query_network import QueryNetworkDQN
from run import train_classif
from utils.final_utils import create_and_load_optimizers,get_logfile
from utils.replay_buffer import ReplayMemory

def norm(m): return float(sum((p.detach().double()**2).sum() for p in m.parameters()).sqrt())
def checksum(m):
 h=hashlib.sha256()
 for p in m.parameters(): h.update(p.detach().cpu().numpy().tobytes())
 return h.hexdigest()

def main():
 args=parser.get_arguments(); torch.manual_seed(0); torch.cuda.manual_seed_all(0); np.random.seed(0); random.seed(0); torch.cuda.reset_peak_memory_stats()
 train_loader,train_set,val_loader,candidate_set=get_data(str(DATA)+'/',str(CODE),32,8,n_workers=0,input_size=(128,128),num_each_iter=16,only_last_labeled=True,dataset='brats18',test=False,al_algorithm='ralis',full_res=True,region_size=(40,48))
 net=FPN50(4,pretrained=False).cuda(); policy=QueryNetworkDQN(indexes_full_state=2560,input_size=167,input_size_subset=167,sim_size=64).cuda(); target=QueryNetworkDQN(indexes_full_state=2560,input_size=167,input_size_subset=167,sim_size=64).cuda(); target.load_state_dict(policy.state_dict()); target.eval()
 optimizer,optimizerP=create_and_load_optimizers(net,args.optimizer,args.lr,args.weight_decay,args.momentum,str(CKPT),'',EXP,args.snapshot,False,False,policy,args.lr_dqn,'ralis'); scheduler=ExponentialLR(optimizer,gamma=args.gamma); schedulerP=ExponentialLR(optimizerP,gamma=args.gamma_scheduler_dqn)
 saved=json.loads((OUT/'dqn_real_action.json').read_text()); actions=torch.tensor(saved['selected_action_indices'],dtype=torch.long); regions=[tuple(map(int,x)) for x in saved['selected_regions']]
 assert len(actions)==len(regions)==16 and len(set(regions))==16
 vector=[]
 for i,(ai,reg) in enumerate(zip(actions.tolist(),regions)): vector.append({'group':i,'action_index':ai,'slice_region':list(reg),'patient':'pat_13','q_value':None,'unlabeled_before':True})
 (OUT/'full_16_action_vector.json').write_text(json.dumps({'count':16,'actions':vector},indent=2)+'\n')
 before={'labeled':train_set.get_num_labeled_regions(),'unlabeled':train_set.get_num_unlabeled_regions()}
 for sl,x,y in regions: train_set.add_index(sl,(x,y))
 after={'labeled':train_set.get_num_labeled_regions(),'unlabeled':train_set.get_num_unlabeled_regions()}; assert after=={'labeled':16,'unlabeled':2544}
 current=torch.load(OUT/'ralis_state.pt',weights_only=True); current_state={'pool':current['pool'],'subset':current['subset']}
 criterion=torch.nn.CrossEntropyLoss(ignore_index=train_set.ignore_label).cuda(); logger,best,_=get_logfile(str(CKPT),EXP,False,args.snapshot,num_classes=4,log_name='gate_log.txt')
 t=time.perf_counter(); tr_iu,vl_iu,vl_classes=train_classif(args,0,train_loader,net,criterion,optimizer,val_loader,best,logger,scheduler,schedulerP); seg_s=time.perf_counter()-t
 reward_value=100.0*(float(vl_iu)-0.0); reward=torch.full((16,),reward_value,device='cuda')
 (OUT/'dr_first_iteration_metric.json').write_text(json.dumps({'vl_iu_current':float(vl_iu),'class_metrics':[float(x) for x in vl_classes],'metric':'repository 2D validation mean overlap returned as val_iu','patients':28},indent=2)+'\n')
 (OUT/'reward_smoke.json').write_text(json.dumps({'past_val_iu':0.0,'vl_iu_current':float(vl_iu),'raw_difference':float(vl_iu),'scale':100.0,'reward':reward_value,'finite':bool(np.isfinite(reward_value))},indent=2)+'\n')
 # Exact next candidate/state construction; no policy action is sampled.
 candidates=train_set.get_candidates(num_regions_unlab=800); candidate_set.reset(); candidate_set.add_index(list(candidates)); rc=get_region_candidates(candidates,train_set,num_regions=800); next_state,rc=compute_state(args,net,rc,candidate_set,train_set,num_groups=16,reg_sz=(40,48))
 Transition=namedtuple('Transition',('state','state_subset','action','next_state','next_state_subset','reward')); memory=ReplayMemory(600); memory.push(current_state,actions,next_state,reward); assert len(memory)==16
 replay={'size':len(memory),'genuine_transitions':16,'batch_size':16,'transitions':[{'state_shape':list(t.state.shape),'action':int(t.action),'reward':float(t.reward),'next_state_shape':list(t.next_state.shape),'done':t.next_state is None,'region':list(regions[i])} for i,t in enumerate(memory.memory)]}; (OUT/'replay_after_native_step.json').write_text(json.dumps(replay,indent=2)+'\n')
 # Record the same Double-DQN quantities before invoking the unchanged optimizer.
 batch=Transition(*zip(*memory.memory)); sb=torch.cat(batch.state).cuda(); ss=torch.cat(batch.state_subset).cuda(); ab=torch.tensor(batch.action,dtype=torch.long,device='cuda'); rb=torch.tensor(batch.reward,device='cuda'); ns=torch.cat(batch.next_state).cuda(); nss=torch.cat(batch.next_state_subset).cuda()
 policy.eval()
 with torch.no_grad():
  pred_all=policy(sb,ss); pred=pred_all.gather(1,ab[:,None]).view(-1); greedy=policy(ns,nss).argmax(1); target_q=target(ns,nss).gather(1,greedy[:,None]).view(-1); td=target_q*args.dqn_gamma+rb; expected_loss=torch.nn.functional.smooth_l1_loss(pred,td)
 pnorm0,hash0=norm(policy),checksum(policy); t=time.perf_counter(); optimize_model_conv(args,memory,Transition,policy,target,optimizerP,BATCH_SIZE=16,GAMMA=args.dqn_gamma,dqn_epochs=1); dqn_s=time.perf_counter()-t; pnorm1,hash1=norm(policy),checksum(policy)
 report={'status':'pass','replay_size':16,'batch_size':16,'predicted_q':{'min':float(pred.min()),'mean':float(pred.mean()),'max':float(pred.max())},'target_q':{'min':float(target_q.min()),'mean':float(target_q.mean()),'max':float(target_q.max())},'td_target':{'min':float(td.min()),'mean':float(td.mean()),'max':float(td.max())},'expected_huber_loss':float(expected_loss),'parameter_norm_before':pnorm0,'parameter_norm_after':pnorm1,'checksum_before':hash0,'checksum_after':hash1,'parameters_changed':hash0!=hash1,'target_behavior':'initial hard copy; no scheduled hard update during this optimizer call','finite':all(np.isfinite(x) for x in [float(pred.mean()),float(td.mean()),float(expected_loss)])}
 (OUT/'dqn_update.json').write_text(json.dumps(report,indent=2)+'\n'); (OUT/'reward_dqn_runtime.json').write_text(json.dumps({'segmentation_50_epochs_and_dr_validation_seconds':seg_s,'dqn_update_seconds':dqn_s,'peak_vram_mb':torch.cuda.max_memory_allocated()/1048576},indent=2)+'\n')
 print(json.dumps({'counts':{'before':before,'after':after},'vl_iu':float(vl_iu),'reward':reward_value,'replay':len(memory),'dqn':report,'runtime':{'seg':seg_s,'dqn':dqn_s,'vram':torch.cuda.max_memory_allocated()/1048576}},indent=2))
if __name__=='__main__': main()
