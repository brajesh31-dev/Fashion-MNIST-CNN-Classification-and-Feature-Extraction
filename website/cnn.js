/* Fixed FashionVision CNN forward pass. All arrays use NHWC / Keras kernel order. */
(function(root){
  "use strict";
  const classes=["T-shirt/top","Trouser","Pullover","Dress","Coat","Sandal","Shirt","Sneaker","Bag","Ankle boot"];
  const shapes=[[[3,3,1,32],[32]],[[3,3,32,64],[64]],[[3,3,64,64],[64]],[[576,64],[64]],[[64,10],[10]]];
  function validate(model){
    if(!model || model.format!=="fashionvision-cnn-v1" || model.normalization!=="uint8_div_255" ||
       JSON.stringify(model.classes)!==JSON.stringify(classes) || !Array.isArray(model.layers) || model.layers.length!==5)
      throw Error("Unsupported model format");
    return model.layers.map((pair,i)=>{
      if(!Array.isArray(pair)||pair.length!==2)throw Error("Invalid layer");
      return pair.map((tensor,j)=>{
        const shape=shapes[i][j], n=shape.reduce((a,b)=>a*b,1);
        if(!tensor||JSON.stringify(tensor.shape)!==JSON.stringify(shape)||!Array.isArray(tensor.values)||
           tensor.values.length!==n||!tensor.values.every(x=>typeof x==="number"&&Number.isFinite(x)&&Math.abs(x)<=3.402823466e38))
          throw Error("Invalid tensor");
        return Float32Array.from(tensor.values);
      });
    });
  }
  function conv(input,h,w,ic,oc,weights,bias){
    const oh=h-2,ow=w-2,out=new Float32Array(oh*ow*oc);
    for(let y=0;y<oh;y++)for(let x=0;x<ow;x++)for(let o=0;o<oc;o++){
      let sum=bias[o];
      for(let ky=0;ky<3;ky++)for(let kx=0;kx<3;kx++)for(let c=0;c<ic;c++)
        sum+=input[((y+ky)*w+x+kx)*ic+c]*weights[((ky*3+kx)*ic+c)*oc+o];
      out[(y*ow+x)*oc+o]=Math.max(0,sum);
    }
    return out;
  }
  function pool(input,h,w,c){
    const oh=Math.floor(h/2),ow=Math.floor(w/2),out=new Float32Array(oh*ow*c);
    for(let y=0;y<oh;y++)for(let x=0;x<ow;x++)for(let k=0;k<c;k++){
      let m=-Infinity;
      for(let dy=0;dy<2;dy++)for(let dx=0;dx<2;dx++)m=Math.max(m,input[((y*2+dy)*w+x*2+dx)*c+k]);
      out[(y*ow+x)*c+k]=m;
    }
    return out;
  }
  function dense(input,weights,bias,relu){
    const out=new Float32Array(bias.length);
    for(let j=0;j<out.length;j++){
      let sum=bias[j];for(let i=0;i<input.length;i++)sum+=input[i]*weights[i*out.length+j];
      out[j]=relu?Math.max(0,sum):sum;
    }return out;
  }
  function forward(pixels,model,inspect=false,classId=null){
    if(!(pixels instanceof Uint8Array)||pixels.length!==784)throw Error("Expected 784 raw uint8 pixels");
    const l=validate(model);
    let x=Float32Array.from(pixels,v=>v/255);
    const a1=conv(x,28,28,1,32,...l[0]);
    x=pool(a1,26,26,32);
    const a2=conv(x,13,13,32,64,...l[1]);
    x=pool(a2,11,11,64);
    const a3=conv(x,5,5,64,64,...l[2]);
    x=a3;
    const hidden=dense(x,...l[3],true);
    x=dense(hidden,...l[4],false);
    const max=Math.max(...x), exp=Array.from(x,v=>Math.exp(v-max)), total=exp.reduce((a,b)=>a+b,0);
    const scores=exp.map(v=>v/total);
    if(!scores.every(Number.isFinite))throw Error("Nonfinite inference result");
    if(!inspect)return scores;
    const selected=classId===null?scores.indexOf(Math.max(...scores)):classId;
    if(!Number.isInteger(selected)||selected<0||selected>9)throw Error("Invalid attribution class");
    const weights=new Float64Array(64), heat=new Float32Array(9);
    for(let i=0;i<576;i++){
      let grad=0;
      for(let j=0;j<64;j++)if(hidden[j]>0)grad+=l[3][0][i*64+j]*l[4][0][j*10+selected];
      weights[i%64]+=grad/9;
    }
    for(let p=0;p<9;p++){
      let value=0;for(let k=0;k<64;k++)value+=a3[p*64+k]*weights[k];
      heat[p]=Math.max(0,value);
    }
    const peak=Math.max(...heat);
    if(!Number.isFinite(peak))throw Error("Nonfinite attribution");
    if(peak>0)for(let i=0;i<9;i++)heat[i]/=peak;
    return {scores,selected,heat,activations:[{name:'conv_1',height:26,width:26,channels:32,values:a1},{name:'conv_2',height:11,width:11,channels:64,values:a2},{name:'conv_3',height:3,width:3,channels:64,values:a3}]};
  }
  const predict=(pixels,model)=>forward(pixels,model,false);
  const inspect=(pixels,model,classId=null)=>forward(pixels,model,true,classId);
  const api={classes,validate,predict,inspect};
  if(typeof module==="object"&&module.exports)module.exports=api;else root.FashionCNN=api;
})(typeof globalThis!=="undefined"?globalThis:this);
