import torch

state = torch.load('checkpoints/pytorch_model.bin', map_location='cpu')
print('type:', type(state))
if isinstance(state, dict):
    print('top-level keys:', list(state.keys())[:10])
    if 'state_dict' in state:
        state = state['state_dict']
print('param count:', len(state))
print('sample keys:', list(state.keys())[:20])
