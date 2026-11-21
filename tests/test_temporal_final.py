import json,tempfile,unittest,hashlib,copy
from pathlib import Path
from unittest.mock import patch
import cv2,numpy as np
from training import test_dmd_temporal_locked as final
class FinalTests(unittest.TestCase):
 def test_reject_validation_subject(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'temporal_test_manifest.json').write_text(json.dumps({'version':'dmd-video-temporal_test-v1','subjects':[7,23,36],'records':[{'subject':5}]}))
   with self.assertRaisesRegex(ValueError,'Train/validation'):final.audit(p)
 def test_frozen_reference_and_sampling(self):
  self.assertEqual(final.LOCK['reference_policy']['hold_s'],{'eyes_closed':1.5,'gaze_away':2.,'distracted_action':2.})
  with self.assertRaisesRegex(ValueError,'locked'):final.run('.','.','unused',sample_fps=2,device='cpu')
 def test_end_to_end_synthetic(self):
  class Fake:
   def __init__(self,bundle,device,policy_config):
    self.manifest={'models':copy.deepcopy(policy_config['models']),'policy':policy_config}
   def process(self,rgb,t,branches):
    return {'timestamp_s':t,'predictions':{},'alerts':{'active':[],'started':[],'ended':[],'unknown':['eyes_closed','gaze_away','distracted_action']}}
   def close(self):pass
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);data=root/'data';data.mkdir();bundle=root/'bundle';bundle.mkdir();records=[]
   (bundle/'manifest.json').write_text(json.dumps({'models':final.LOCK['policy']['models']}))
   for kind,camera,label in [('gaze','face','gaze_zone/front'),('drowsiness','face','eyes_state/open'),('distraction','body','driver_actions/safe_drive')]:
    for subject in [7,23,36]:
     name=f'{kind}_{subject}';video=data/(name+'.avi')
     w=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),29.76,(64,64));self.assertTrue(w.isOpened())
     for i in range(10):w.write(np.zeros((64,64,3),np.uint8))
     w.release()
     doc={'openlabel':{'objects':{'0':{'type':'driver','name':str(subject)}},'streams':{c+'_camera':{'uri':video.name,'stream_properties':{'sync':{'frame_shift':0}}} for c in ['face','body','hands']},'actions':{'0':{'type':label,'frame_intervals':[{'frame_start':0,'frame_end':9}]}}}}
     ann=data/(name+'_ann.json');ann.write_text(json.dumps(doc))
     records.append({'kind':kind,'subject':subject,'camera':camera,'delay':0,'video':video.name,'annotation':ann.name,'video_sha256':final.digest(video),'annotation_sha256':final.digest(ann)})
   (data/'temporal_test_manifest.json').write_text(json.dumps({'version':'dmd-video-temporal_test-v1','subjects':[7,23,36],'records':records}))
   with patch.object(final,'DriverSystem',Fake):r=final.run(data,bundle,root/'out',device='cpu')
   self.assertEqual(len(r['sessions']),9);self.assertFalse(r['policy_tuned_in_this_run'])
   self.assertTrue((root/'out/COMPLETE.json').is_file())
   self.assertEqual(r['sessions'][0]['frame_metrics']['gaze']['prediction_coverage'],0.)
if __name__=='__main__':unittest.main()
