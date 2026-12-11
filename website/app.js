"use strict";
const el=id=>document.getElementById(id);
const canvas=el("preview"),ctx=canvas.getContext("2d",{willReadFrequently:true});
let model=null,pixels=null,bitmap=null,imageVersion=0,modelVersion=0,inspection=null;
const update=()=>{el("predict").disabled=!(model&&pixels);el("inspect").disabled=!(model&&pixels);inspection=null;for(const id of ["activation","heatmap"]){const cv=el(id);cv.getContext("2d").clearRect(0,0,cv.width,cv.height);}el("feature-status").textContent=model&&pixels?"Ready to inspect.":"Load a compatible model and image first.";el("activation-summary").textContent="No activation computed.";el("heat-summary").textContent="No attribution computed.";el("scores").replaceChildren();el("prediction").textContent=model&&pixels?"Ready for local inference.":"Waiting for a model and an image.";};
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

FashionCNN.classes.forEach((name,i)=>el("attribution-class").add(new Option(name,String(i))));
function paint(canvas,values,width,height){
  canvas.width=width;canvas.height=height;
  const context=canvas.getContext("2d"), image=context.createImageData(width,height);
  const max=Math.max(0,...values);
  for(let i=0;i<values.length;i++){
    const t=max?Math.max(0,values[i])/max:0;
    image.data[i*4]=Math.round(235*t);
    image.data[i*4+1]=Math.round(140*t*t);
    image.data[i*4+2]=Math.round(40+150*t);
    image.data[i*4+3]=255;
  }
  context.putImageData(image,0,0);
}
function renderFeatures(){
  if(!inspection)return;
  const layer=inspection.activations[Number(el("feature-layer").value)];
  const slider=el("feature-channel");slider.max=layer.channels-1;
  const channel=Math.min(Number(slider.value),layer.channels-1);slider.value=channel;
  const values=Array.from({length:layer.height*layer.width},(_,i)=>layer.values[i*layer.channels+channel]);
  paint(el("activation"),values,layer.width,layer.height);
  el("activation-summary").textContent=layer.name+" · channel "+channel+" · "+layer.width+" × "+layer.height+" · range "+Math.min(...values).toFixed(4)+" to "+Math.max(...values).toFixed(4)+" (individual scale)";
  paint(el("heatmap"),Array.from(inspection.heat),3,3);
  el("heat-summary").textContent="Target: "+FashionCNN.classes[inspection.selected]+" · normalized values: "+Array.from(inspection.heat,v=>v.toFixed(2)).join(", ");
}
function inspectResponse(){
  if(!model||!pixels)return;
  try{
    const choice=el("attribution-class").value;
    inspection=FashionCNN.inspect(pixels,model,choice===""?null:Number(choice));
    renderFeatures();el("feature-status").textContent="Computed from the supplied model and current image.";
  }catch(e){inspection=null;el("feature-status").textContent="Inspection failed: "+e.message;}
}
el("inspect").addEventListener("click",inspectResponse);
el("feature-layer").addEventListener("change",renderFeatures);
el("feature-channel").addEventListener("input",renderFeatures);
el("attribution-class").addEventListener("change",()=>{if(inspection)inspectResponse();});
function appendRow(body,cells,header=false){
  const tr=document.createElement("tr");
  cells.forEach((value,i)=>{const td=document.createElement(header||i===0?"th":"td");if(header)td.scope="col";else if(i===0)td.scope="row";td.textContent=value;tr.append(td);});body.append(tr);
}
function loadReport(inputId,statusId,bodyId,render){
  let revision=0;
  el(inputId).addEventListener("change",async()=>{
    const version=++revision,body=el(bodyId);body.replaceChildren();
    const f=el(inputId).files[0];el(statusId).textContent="No report loaded.";if(!f)return;
    try{
      if(f.size>1000000)throw Error("Report exceeds 1 MB");
      const data=JSON.parse(await f.text());if(version!==revision)return;
      render(data,body,el(statusId));
    }catch(e){if(version!==revision)return;body.replaceChildren();el(statusId).textContent="Report rejected: "+e.message;}
  });
}
loadReport("history-file","history-status","history-rows",(d,body,status)=>{
  const keys=["accuracy","val_accuracy","loss","val_loss"],n=d?.accuracy?.length;
  if(!Number.isInteger(n)||n<1||n>1000||!keys.every((k,i)=>Array.isArray(d[k])&&d[k].length===n&&d[k].every(v=>Number.isFinite(v)&&v>=0&&(i>=2||v<=1))))throw Error("Invalid history");
  for(let i=0;i<n;i++)appendRow(body,[i+1,...keys.map(k=>d[k][i].toFixed(4))]);
  status.textContent=n+" recorded epochs (unverified local report).";
});
loadReport("metrics-file","metrics-status","matrix-rows",(d,body,status)=>{
  const m=d?.confusion_matrix;
  if(!Array.isArray(m)||m.length!==10||!m.every(r=>Array.isArray(r)&&r.length===10&&r.every(v=>Number.isSafeInteger(v)&&v>=0))||!Number.isSafeInteger(d.test_count)||d.test_count<=0||!Number.isFinite(d.accuracy)||d.accuracy<0||d.accuracy>1)throw Error("Invalid evaluation");
  const total=m.flat().reduce((a,b)=>a+b,0),correct=m.reduce((a,r,i)=>a+r[i],0);
  if(total!==d.test_count||Math.abs(correct/total-d.accuracy)>1e-6)throw Error("Inconsistent confusion counts");
  appendRow(body,["True / predicted",...Array.from({length:10},(_,i)=>i)],true);
  m.forEach((r,i)=>appendRow(body,[i,...r]));
  status.textContent="Reported accuracy: "+(d.accuracy*100).toFixed(2)+"% · "+total+" samples (unverified local report).";
});

el("bundled-model").addEventListener("click",async()=>{
  const version=++modelVersion;model=null;el("model").value="";update();el("model-status").textContent="Loading verified experiment model.";
  try{
    const response=await fetch("model/browser-model.json",{cache:"no-store"});
    if(!response.ok)throw Error("Model not included in this preview");
    const bytes=await response.arrayBuffer();
    if(bytes.byteLength>8000000)throw Error("Model exceeds size limit");
    const hash=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes)),x=>x.toString(16).padStart(2,"0")).join("");
    if(hash!=="d3ce52a02094c2052a4892d2c235cfbee5e0b867883bdb5886c26a138d7b86e1")throw Error("Model integrity check failed");
    const candidate=JSON.parse(new TextDecoder().decode(bytes));
    FashionCNN.validate(candidate);
    if(!provenanceOK(candidate.provenance)||candidate.provenance.checkpoint_sha256!=="653d9dcff8a033d9ac85bb75078b9723cb220ecf4c5da251ea7548980b18ef27")throw Error("Checkpoint mismatch");
    if(version!==modelVersion)return;
    model=candidate;el("model-status").textContent="Verified experiment model loaded (run 48850267144).";update();
  }catch(e){if(version!==modelVersion)return;el("model-status").textContent="Bundled model unavailable: "+e.message+". Load an exported JSON locally.";update();}
});
