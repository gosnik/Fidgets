@block checkpoint_types
struct CheckpointRecord {uvec4 data;};
@end
@cs checkpoint_save_cs
@include_block checkpoint_types
layout(binding=0) buffer checkpoint_source {CheckpointRecord source[];};
layout(binding=1) buffer checkpoint_saved {CheckpointRecord saved[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<uint(saved.length()))saved[i].data=source[i].data;}
@end
@program checkpoint_save checkpoint_save_cs
@cs checkpoint_gate_cs
@include_block checkpoint_types
layout(binding=0) buffer checkpoint_metadata {CheckpointRecord metadata[];};
layout(binding=1) buffer checkpoint_gate {CheckpointRecord gate[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u)gate[0].data=metadata[0].data;}
@end
@program checkpoint_gate checkpoint_gate_cs
@cs checkpoint_restore_cs
@include_block checkpoint_types
layout(binding=0) buffer checkpoint_restore_saved {CheckpointRecord saved[];};
layout(binding=1) buffer checkpoint_restore_target {CheckpointRecord destination[];};
layout(binding=2) buffer checkpoint_restore_gate {CheckpointRecord gate[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<uint(destination.length())&&gate[0].data.z!=0u)destination[i].data=saved[i].data;}
@end
@program checkpoint_restore checkpoint_restore_cs
