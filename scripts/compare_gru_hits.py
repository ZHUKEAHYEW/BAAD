"""Trial the official GRU checkpoint against existing reports; never overwrite reports.

Run with TensorFlow installed in an isolated environment:
  python scripts/compare_gru_hits.py --checkpoint /path/to/mm_weights/shuttlepose/150 \
      outputs/webui/<job_id> [outputs/webui/<another_job>]
"""
import tensorflow as tf
import numpy as np
import json,time
from pathlib import Path
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("reports", nargs="+", type=Path)
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
reader=tf.train.load_checkpoint(args.checkpoint)
variables=reader.get_variable_to_shape_map()

inputs=tf.keras.Input((14,70))
dense=tf.keras.layers.Dense(32,activation='relu')
gru1=tf.keras.layers.GRU(32,return_sequences=True)
gru2=tf.keras.layers.GRU(32)
head=tf.keras.layers.Dense(3,activation='softmax')
model=tf.keras.Model(inputs,head(gru2(gru1(dense(inputs)))))
# Strictly load Dense + two GRUs + head tensors from the published checkpoint.
for key,shape in variables.items():
 if shape==[70,32] and 'optimizer' not in key: embed=key.rsplit('/',3)[0]
 if shape==[32,3] and 'optimizer' not in key: output=key.rsplit('/',3)[0]
def weight(prefix,name):
 return reader.get_tensor(prefix+'/'+name+'/.ATTRIBUTES/VARIABLE_VALUE')
dense.set_weights([weight(embed,'kernel'),weight(embed,'bias')])
head.set_weights([weight(output,'kernel'),weight(output,'bias')])
gruprefix=sorted(k.rsplit('/',3)[0] for k,s in variables.items() if s==[32,96] and '/kernel/' in k and 'optimizer' not in k)
if len(gruprefix) != 2:
 raise ValueError("Expected exactly two GRU layers in official checkpoint")
for layer,prefix in zip([gru1,gru2],gruprefix):
 layer.set_weights([weight(prefix,'kernel'),weight(prefix,'recurrent_kernel'),weight(prefix,'bias')])
for directory in args.reports:
 job=directory.name
 metadata=json.loads((directory/'metadata.json').read_text())
 records=[json.loads(line) for line in (directory/'detections.jsonl').read_text().splitlines() if line]
 width,height=metadata['video']['width'],metadata['video']['height']
 features=np.zeros((len(records),70),np.float32)
 for i,r in enumerate(records):
  point=r.get('shuttlecock',{}).get('image')
  if point: features[i,:2]=np.array(point)/[width,height]
  for player,start in [('lower',2),('upper',36)]:
   pose=r.get('players',{}).get(player,{}).get('pose_keypoints')
   if pose and len(pose)==17: features[i,start:start+34]=(np.array(pose)[:,:2]/[width,height]).reshape(-1)
 windows=np.stack([features[i:i+14] for i in range(len(features)-13)])
 t=time.time();probs=model(windows,training=False).numpy()
 out=root/'outputs/hit-model-comparison'/job;out.mkdir(parents=True,exist_ok=True)
 np.save(out/'gru-probabilities.npy',probs)
 # Windows predict a hit in their last six frames, not an exact contact frame.
 segments=[];start=None;side=None
 labels=np.argmax(probs,axis=1);labels[np.max(probs,axis=1)<.5]=0
 for i,label in enumerate(np.r_[labels,0]):
  if start is not None and label!=side:
   indices=np.arange(start,i);best=int(indices[np.argmax(probs[start:i,side])]);end_record=records[best+13]
   segments.append({'player':'near' if side==1 else 'far','window_end_frame':end_record['frame'],'possible_hit_frames':[records[best+8]['frame'],end_record['frame']], 'window_end_time_sec':end_record['time_sec'],'confidence':float(probs[best,side])})
   start=None
  if label and start is None:start=i;side=int(label)
 # Upstream default naive decoder: threshold .95 and chronological >0.5s separation.
 naive=[];last=-1000000
 fps=float(metadata['video']['fps'])
 for i,prob in enumerate(probs):
  label=int(np.argmax(prob))
  if label and float(prob[label])>.95 and i>last+int(fps/2):
   last=i
   naive.append({'player':'near' if label==1 else 'far',
                 'possible_hit_frames':[records[i+8]['frame'],records[i+13]['frame']],
                 'window_end_time_sec':records[i+13]['time_sec'], 'confidence':float(prob[label])})
 existing=json.loads((directory/'rallies.json').read_text())
 report={'job_id':job, 'existing_model':existing.get('method'),
         'existing_stroke_count':existing.get('stroke_count'),
         'upstream_naive_threshold':.95,'upstream_naive_events':naive,
         'upstream_naive_event_count':len(naive),'mode':'experimental-only','window_length':14,'positive_last_frames':6,'threshold':.5,'runtime_sec':time.time()-t,'window_classes':{str(i):int((labels==i).sum()) for i in range(3)},'event_regions':segments,'event_region_count':len(segments),'note':'Contiguous same-class positive windows merged; no frame-level accuracy claim.'}
 (out/'gru-trial.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
 print(json.dumps({k:report[k] for k in ['job_id','existing_stroke_count','event_region_count','upstream_naive_event_count']},ensure_ascii=False),flush=True)
