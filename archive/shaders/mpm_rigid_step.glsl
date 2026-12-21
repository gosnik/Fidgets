@cs mrs_clock_cs
struct StepRecord{uvec4 data;};
layout(binding=0) buffer mrs_material_settings{StepRecord material_settings[];};
layout(binding=1) buffer mrs_rigid_settings{StepRecord rigid_settings[];};
layout(binding=2) buffer mrs_metadata{StepRecord metadata[];};
layout(binding=3) buffer mrs_body_metadata{StepRecord body_metadata[];};
layout(binding=4) buffer mrs_trial_settings{StepRecord trial_settings[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;vec4 a=uintBitsToFloat(material_settings[0].data),b=uintBitsToFloat(rigid_settings[0].data);if(any(notEqual(a,b))||a.x<=0.0||any(greaterThan(floatBitsToUint(a)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu)))){metadata[0].data.z|=16777216u;metadata[0].data.y=0u;}body_metadata[0].data=metadata[0].data;trial_settings[0].data=uvec4(rigid_settings[0].data.x,0u,0u,0u);trial_settings[1].data=rigid_settings[1].data;}
@end
@program mrs_clock mrs_clock_cs
