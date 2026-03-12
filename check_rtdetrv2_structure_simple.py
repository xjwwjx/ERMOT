import torch

checkpoint_path = './rtdetrv2_r50vd_6x_coco_ema.pth'
output_file = 'rtdetrv2_module_keys.txt'

checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

print("=" * 80)
print("RT-DETRv2 Model Structure - Module Keys Summary")
print("=" * 80)
print(f"\nCheckpoint keys: {list(checkpoint.keys())}\n")

if 'ema' in checkpoint:
    state_dict = checkpoint['ema']['module']
    print(f"Total number of parameters: {len(state_dict)}\n")
    
    # Group by module
    modules = {}
    for k, v in state_dict.items():
        module = k.split('.')[0]
        if module not in modules:
            modules[module] = []
        modules[module].append((k, v.shape))
    
    # Save all module keys to file
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("RT-DETRv2 Model Module Keys\n")
        f.write("=" * 80 + "\n\n")
        
        for module in sorted(modules.keys()):
            f.write(f"\n{module} ({len(modules[module])} parameters):\n")
            f.write("-" * 80 + "\n")
            for k, shape in modules[module]:
                f.write(f"  {k}: {shape}\n")
            f.write("\n")
    
    print(f"\nAll module keys saved to: {output_file}")
    
    # Print summary
    print("=" * 80)
    print("Module Summary:")
    print("=" * 80)
    print(f"{'Module Name':<30} | {'Num Params':>12} | {'Sample Keys'}")
    print("-" * 80)
    
    for module in sorted(modules.keys()):
        num_params = len(modules[module])
        sample_keys = [k for k, _ in modules[module][:3]]
        sample_keys_str = ", ".join([k.split('.')[-1][:20] for k in sample_keys])
        if len(modules[module]) > 3:
            sample_keys_str += ", ..."
        print(f"{module:<30} | {num_params:>12} | {sample_keys_str}")
    
    print("\n" + "=" * 80)
    print("All Module Keys:")
    print("=" * 80)
    for module in sorted(modules.keys()):
        print(f"\n{module}:")
        for k, shape in modules[module]:
            print(f"  {k}: {shape}")
else:
    print("No 'ema' key found in checkpoint")
