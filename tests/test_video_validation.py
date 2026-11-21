import json,tempfile,unittest
from pathlib import Path
from training.validate_dmd_video import audit,checked_path,event_summary
class VideoValidationTests(unittest.TestCase):
 def test_reject_test_before_reading_video(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'validation_manifest.json').write_text(json.dumps({'version':'dmd-video-validation-v1','subjects':[5,13,29],'records':[{'subject':7}]}))
   with self.assertRaisesRegex(ValueError,'Train/test'):audit(p)
 def test_path_escape(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises(ValueError):checked_path(Path(d),'../not_allowed')
 def test_proxy_events_unknown_and_false_start(self):
  rows=[]
  for t,gt,ref,pred,started in [(0,False,False,False,False),(.5,False,False,True,True),(1,None,False,False,False),(1.5,True,True,False,False),(2,True,True,True,True),(2.5,None,False,False,False)]:
   rows.append({'timestamp_s':t,'reference_signals':{'eyes_closed':gt},'reference_alerts':{'active':['eyes_closed'] if ref else []},'alerts':{'active':['eyes_closed'] if pred else [],'started':['eyes_closed'] if started else []}})
  r=event_summary(rows,'eyes_closed')
  self.assertEqual(r['reference_events'],1);self.assertEqual(r['detected_reference_events'],1)
  self.assertEqual(r['detection_delays_s'],[.5]);self.assertEqual(r['false_starts_on_negative_frames'],1)
  self.assertEqual(r['negative_annotated_seconds'],.5)
if __name__=='__main__':unittest.main()
