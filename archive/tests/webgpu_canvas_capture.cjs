// Diagnostic readback after interaction checks. Some Vulkan compositors return
// black Playwright screenshots despite a correctly rendered WebGPU canvas.
exports.install = async page => page.addInitScript(() => {
  if(typeof GPUCanvasContext==='undefined')return;
  let device,texture,format;
  const configure=GPUCanvasContext.prototype.configure;
  GPUCanvasContext.prototype.configure=function(description){
    device=description.device;format=description.format;
    return configure.call(this,{
      ...description,
      usage:(description.usage||GPUTextureUsage.RENDER_ATTACHMENT)|GPUTextureUsage.COPY_SRC
    });
  };
  const get=GPUCanvasContext.prototype.getCurrentTexture;
  GPUCanvasContext.prototype.getCurrentTexture=function(){
    texture=get.call(this);return texture;
  };
  const submit=GPUQueue.prototype.submit;
  GPUQueue.prototype.submit=function(commands){
    submit.call(this,commands);
    if(!window.captureNext||!texture)return;
    window.captureNext=false;
    const width=texture.width,height=texture.height,row=(width*4+255)&~255;
    const buffer=device.createBuffer({
      size:row*height,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ
    });
    const encoder=device.createCommandEncoder();
    encoder.copyTextureToBuffer({texture},{buffer,bytesPerRow:row},{width,height});
    submit.call(this,[encoder.finish()]);
    window.captured=buffer.mapAsync(GPUMapMode.READ).then(()=>{
      const data=new Uint8Array(buffer.getMappedRange());
      const pixels=new Uint8ClampedArray(width*height*4);
      for(let y=0;y<height;y++)pixels.set(data.subarray(y*row,y*row+width*4),y*width*4);
      if(format.startsWith('bgra'))for(let i=0;i<pixels.length;i+=4){
        const red=pixels[i];pixels[i]=pixels[i+2];pixels[i+2]=red;
      }
      const canvas=document.createElement('canvas');
      canvas.width=width;canvas.height=height;
      canvas.getContext('2d').putImageData(new ImageData(pixels,width,height),0,0);
      buffer.unmap();buffer.destroy();
      return canvas.toDataURL();
    });
  };
});
exports.capture = async page => {
  await page.evaluate(()=>{window.captured=undefined;window.captureNext=true;});
  await page.waitForFunction(()=>window.captured,null,{polling:100});
  const data=await page.evaluate(()=>window.captured);
  return Buffer.from(data.split(',')[1],'base64');
};
