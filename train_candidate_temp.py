from pathlib import Path
import json
from ultralytics import YOLO
import yaml
source = Path(r'C:\Users\ACER\Downloads\EchoCare_currency_medicine_yolo_v1')
repo = Path.cwd()
model_path = repo / 'models' / 'echocare_vision' / 'yolov8n-coco.pt'
work = repo / 'runs' / 'train_currency_medicine'
manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
classes = ['person','bicycle','car','motorcycle','airplane','bus','train','truck','boat','traffic light','fire hydrant','stop sign','parking meter','bench','bird','cat','dog','horse','sheep','cow','elephant','bear','zebra','giraffe','backpack','umbrella','handbag','tie','suitcase','frisbee','skis','snowboard','sports ball','kite','baseball bat','baseball glove','skateboard','surfboard','tennis racket','bottle','wine glass','cup','fork','knife','spoon','bowl','banana','apple','sandwich','orange','broccoli','carrot','hot dog','pizza','donut','cake','chair','couch','potted plant','bed','dining table','toilet','tv','laptop','mouse','remote','keyboard','cell phone','microwave','oven','toaster','sink','refrigerator','book','clock','vase','scissors','teddy bear','hair drier','toothbrush', *manifest['classes']]
assert len(classes)==90 and len(set(classes))==90
work.mkdir(parents=True, exist_ok=True)
yaml_path=work/'data-90-class.yaml'
yaml_path.write_text(yaml.safe_dump({'path':source.as_posix(),'train':'splits/train.txt','val':'splits/val.txt','test':'splits/test.txt','names':classes},allow_unicode=True,sort_keys=False),encoding='utf-8')
model=YOLO(str(model_path))
print('START', {'device':'cpu','epochs':1,'images':len(manifest['items']),'classes':len(classes)}, flush=True)
result=model.train(data=str(yaml_path),epochs=1,imgsz=416,batch=2,device='cpu',workers=0,project=str(work),name='coco_plus_vnd_pill_candidate',exist_ok=True,pretrained=True,patience=1,plots=False,save=True,val=True,verbose=True)
print('TRAIN_DONE',result.save_dir,flush=True)
