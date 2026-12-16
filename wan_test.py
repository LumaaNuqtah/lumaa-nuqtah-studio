import os,sys,time,json,shutil,subprocess,glob,urllib.request
os.chdir("/content")
PROMPT=("Cinematic semi-realistic vertical video, a cheerful young Arab woman Kiki in her late twenties with wavy dark brown shoulder-length hair, hazel eyes, golden-yellow jacket, holds a glowing brass key in a Saudi home hallway, surprised joyful expression, a young Arab man Zuzu with short black hair, round thin glasses and light beard, emerald green shirt, points at a closed door, warm sunlight, smooth camera push-in, detailed faces, no text, no watermark")
NEGATIVE="blurry, distorted face, extra fingers, deformed hands, watermark, text, logo, low quality, static, flickering"
W,H,FRAMES,STEPS,SEED=480,832,73,20,42
def sh(cmd):
 print("+"," ".join(cmd));subprocess.run(cmd,check=True)
if not os.path.isdir("ComfyUI"):
 sh(["git","clone","--depth","1","https://github.com/comfyanonymous/ComfyUI"])
if not os.path.isdir("ComfyUI/custom_nodes/ComfyUI-GGUF"):
 sh(["git","clone","--depth","1","https://github.com/city96/ComfyUI-GGUF","ComfyUI/custom_nodes/ComfyUI-GGUF"])
reqs=[l.strip() for l in open("ComfyUI/requirements.txt") if l.strip() and not l.strip().lower().startswith(("torch","#"))]
sh([sys.executable,"-m","pip","install","-q","gguf","protobuf","sentencepiece","huggingface_hub","requests"]+reqs)
from huggingface_hub import hf_hub_download
M="ComfyUI/models"
hf_hub_download("QuantStack/Wan2.2-TI2V-5B-GGUF","Wan2.2-TI2V-5B-Q5_K_M.gguf",local_dir=f"{M}/diffusion_models")
hf_hub_download("city96/umt5-xxl-encoder-gguf","umt5-xxl-encoder-Q4_K_M.gguf",local_dir=f"{M}/text_encoders")
p=hf_hub_download("Comfy-Org/Wan_2.2_ComfyUI_Repackaged","split_files/vae/wan2.2_vae.safetensors",local_dir="/content/_vae")
os.makedirs(f"{M}/vae",exist_ok=True);shutil.copy(p,f"{M}/vae/wan2.2_vae.safetensors")
print("models ready",flush=True)
def alive():
 try:
  urllib.request.urlopen("http://127.0.0.1:8188/system_stats",timeout=3);return True
 except Exception:return False
if not alive():
 log=open("/content/comfy.log","w")
 proc=subprocess.Popen([sys.executable,"main.py","--listen","127.0.0.1","--port","8188","--lowvram","--use-pytorch-cross-attention","--preview-method","none"],cwd="ComfyUI",stdout=log,stderr=subprocess.STDOUT)
 for _ in range(90):
  if alive():break
  if proc.poll() is not None:raise RuntimeError(open("/content/comfy.log").read()[-3000:])
  time.sleep(2)
print("ComfyUI running",flush=True)
wf={"1":{"class_type":"UnetLoaderGGUFAdvanced","inputs":{"unet_name":"Wan2.2-TI2V-5B-Q5_K_M.gguf","dequant_dtype":"float16","patch_dtype":"float16","patch_on_device":False}},"2":{"class_type":"ModelSamplingSD3","inputs":{"model":["1",0],"shift":8.0}},"3":{"class_type":"CLIPLoaderGGUF","inputs":{"clip_name":"umt5-xxl-encoder-Q4_K_M.gguf","type":"wan"}},"4":{"class_type":"CLIPTextEncode","inputs":{"clip":["3",0],"text":PROMPT}},"5":{"class_type":"CLIPTextEncode","inputs":{"clip":["3",0],"text":NEGATIVE}},"6":{"class_type":"VAELoader","inputs":{"vae_name":"wan2.2_vae.safetensors"}},"7":{"class_type":"Wan22ImageToVideoLatent","inputs":{"vae":["6",0],"width":W,"height":H,"length":FRAMES,"batch_size":1}},"8":{"class_type":"KSampler","inputs":{"model":["2",0],"positive":["4",0],"negative":["5",0],"latent_image":["7",0],"seed":SEED,"steps":STEPS,"cfg":5.0,"sampler_name":"uni_pc","scheduler":"simple","denoise":1.0}},"9":{"class_type":"VAEDecodeTiled","inputs":{"samples":["8",0],"vae":["6",0],"tile_size":512,"overlap":64,"temporal_size":64,"temporal_overlap":8}},"10":{"class_type":"CreateVideo","inputs":{"images":["9",0],"fps":24.0}},"11":{"class_type":"SaveVideo","inputs":{"video":["10",0],"filename_prefix":"video/zuzu_kiki","format":"auto","codec":"auto"}}}
import requests
r=requests.post("http://127.0.0.1:8188/prompt",json={"prompt":wf},timeout=60);r.raise_for_status();pid=r.json()["prompt_id"];print("generating",pid,flush=True)
t0=time.time()
while True:
 h=requests.get(f"http://127.0.0.1:8188/history/{pid}",timeout=30).json()
 if pid in h:
  st=h[pid].get("status",{})
  if st.get("status_str")=="error":raise RuntimeError(json.dumps(st)[:3000])
  if st.get("completed"):break
 if time.time()-t0>5400:raise TimeoutError("90min")
 print(int(time.time()-t0),"s",flush=True);time.sleep(20)
outs=sorted(glob.glob("ComfyUI/output/**/*.mp4",recursive=True),key=os.path.getmtime);assert outs
shutil.copy(outs[-1],"/content/zuzu_kiki_test.mp4");print("done",os.path.getsize("/content/zuzu_kiki_test.mp4"),flush=True)
from google.colab import files;files.download("/content/zuzu_kiki_test.mp4")
