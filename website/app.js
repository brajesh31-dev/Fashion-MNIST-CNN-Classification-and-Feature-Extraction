"use strict";
const el=id=>document.getElementById(id);
const canvas=el("preview"),ctx=canvas.getContext("2d",{willReadFrequently:true});
let model=null,pixels=null,bitmap=null,imageVersion=0,modelVersion=0;
const update=()=>{el("predict").disabled=!(model&&pixels);el("scores").replaceChildren();el("prediction").textContent=model&&pixels?"Ready for local inference.":"Waiting for a model and an image.";};
const provenanceOK=p=>p&&p.kind==="trained_checkpoint"&&/^[a-f0-9]{64}$/.test(p.checkpoint_sha256||"")&&p.metadata?.normalization==="single"&&p.metadata?.parameters===93322&&p.test_count===10000&&Number.isFinite(p.test_accuracy)&&p.test_accuracy>=0&&p.test_accuracy<=1;
el("model").addEventListener("change",async()=>{
  const version=++modelVersion;model=null;update();
  const f=el("model").files[0];if(!f){el("model-status").textContent="No model loaded.";return;}
  try{
    if(f.size>8000000)throw Error("Model file exceeds 8 MB");
    const candidate=JSON.parse(await f.text());if(version!==modelVersion)return;
    FashionCNN.validate(candidate);
    if(!provenanceOK(candidate.provenance))throw Error("Missing trained-checkpoint metadata");
    model=candidate;el("model-status").textContent="Compatible model loaded. Artifact provenance is self-reported.";
  }catch(e){if(version!==modelVersion)return;el("model-status").textContent="Model rejected: "+e.message;}
  update();
});
function renderImage(){
  if(!bitmap)return;
  ctx.fillStyle="#000";ctx.fillRect(0,0,28,28);
  const scale=Math.min(28/bitmap.width,28/bitmap.height),w=bitmap.width*scale,h=bitmap.height*scale;
  ctx.drawImage(bitmap,(28-w)/2,(28-h)/2,w,h);
  const image=ctx.getImageData(0,0,28,28);
  pixels=new Uint8Array(784);
  for(let i=0;i<784;i++){
    const j=i*4;let value=Math.round(.299*image.data[j]+.587*image.data[j+1]+.114*image.data[j+2]);
    if(el("invert").checked)value=255-value;
    pixels[i]=value;image.data[j]=image.data[j+1]=image.data[j+2]=value;image.data[j+3]=255;
  }
  ctx.putImageData(image,0,0);el("image-status").textContent="784 grayscale pixels ready.";update();
}
el("image").addEventListener("change",async()=>{
  const version=++imageVersion;pixels=null;if(bitmap)bitmap.close();bitmap=null;ctx.clearRect(0,0,28,28);update();
  const f=el("image").files[0];if(!f){el("image-status").textContent="Choose an image to preview.";return;}
  try{
    if(f.size>5000000||!["image/png","image/jpeg","image/webp"].includes(f.type))throw Error("Choose a supported image under 5 MB");
    const decoded=await createImageBitmap(f);if(version!==imageVersion){decoded.close();return;}
    if(decoded.width*decoded.height>16000000){decoded.close();throw Error("Image dimensions exceed limit");}
    bitmap=decoded;renderImage();
  }catch(e){if(version!==imageVersion)return;el("image-status").textContent="Image rejected: "+e.message;update();}
});
el("invert").addEventListener("change",renderImage);
el("predict").addEventListener("click",()=>{
  el("scores").replaceChildren();
  try{
    if(!model||!pixels)return;
    const scores=FashionCNN.predict(pixels,model).map((score,i)=>({score,name:FashionCNN.classes[i]})).sort((a,b)=>b.score-a.score);
    el("prediction").textContent="Highest model score: "+scores[0].name;
    for(const {score,name} of scores){
      const li=document.createElement("li"),label=document.createElement("span"),value=document.createElement("span"),bar=document.createElement("progress");
      label.textContent=name;value.textContent=(score*100).toFixed(2)+"%";bar.max=1;bar.value=score;bar.setAttribute("aria-label",name+" score");li.append(label,value,bar);el("scores").append(li);
    }
  }catch(e){el("prediction").textContent="Inference failed: "+e.message;}
});
FashionCNN.classes.forEach((name,i)=>{
  const card=document.createElement("article"),number=document.createElement("small"),title=document.createElement("strong");
  number.textContent="Class "+i;title.textContent=name;card.append(number,title);el("classes").append(card);
});
const layers=[
["Input","28 × 28 × 1","A grayscale image with one channel."],
["Conv2D · 32","26 × 26 × 32","Valid 3 × 3 convolution followed by ReLU."],
["Max pooling","13 × 13 × 32","2 × 2 windows with stride 2."],
["Conv2D · 64","11 × 11 × 64","Second valid convolution and ReLU."],
["Max pooling","5 × 5 × 64","Reduces spatial dimensions."],
["Conv2D · 64","3 × 3 × 64","Final convolution and ReLU."],
["Flatten","576","Reshapes features in channels-last order."],
["Dense · 64","64","Fully connected layer with ReLU."],
["Softmax","10","Class scores normalized to sum to one."]];
layers.forEach(([name,shape,description],i)=>{
  const b=document.createElement("button");b.type="button";b.textContent=name;b.setAttribute("aria-pressed",String(i===0));
  b.addEventListener("click",()=>{for(const item of el("layers").children)item.setAttribute("aria-pressed",String(item===b));el("layer-name").textContent=name;el("layer-shape").textContent=shape;el("layer-desc").textContent=description;});
  el("layers").append(b);
});
