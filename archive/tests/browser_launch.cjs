// Visible test windows use the user's leftmost display and cannot activate it.
const {execFileSync}=require('node:child_process');
const path=require('node:path');
module.exports=function browserLaunch(options){
 if(options.headless||process.platform!=='linux')return options;
 const policy=JSON.parse(execFileSync('python3',[
  path.join(__dirname,'../tools/run_test.py'),'--browser-options'],{encoding:'utf8'}));
 // Explicit Vulkan keeps hardware WebGPU available with the X11 window policy.
 const args=options.args||[];
 if(args.includes('--enable-unsafe-webgpu')){
  if(!args.some(arg=>arg.startsWith('--use-angle=')))policy.args.push('--use-angle=vulkan');
  if(!args.some(arg=>arg.startsWith('--enable-features=')))policy.args.push('--enable-features=Vulkan');
 }
 policy.env.FIDGETS_TEST_BROWSER_MAIN='1';
 return {...options,env:policy.env,args:[...(options.args||[]),...policy.args]};
};
