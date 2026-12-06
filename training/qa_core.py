import torch
from core import objective,group_weights,update_group
q=torch.nn.functional.normalize(torch.randn(4,8),dim=1).requires_grad_();p=q.detach().clone().requires_grad_();n=-q.detach().clone().requires_grad_()
k=torch.tensor([[1,11,21],[2,12,22],[3,13,23],[4,14,24]])
t=torch.tensor([[3.,-2.]]*4);a=torch.zeros(4)
good,_,_=objective(q,p,n,k,t,a);bad,_,_=objective(q,-p,-n,k,t,a)
assert torch.isfinite(good) and good<bad,(good,bad);good.backward();assert torch.isfinite(q.grad).all()
w=torch.zeros(5);update_group(w,2,torch.tensor(2.),.1);assert group_weights(w)[2]>group_weights(w)[0]
print('CPU objective tests passed:',good.item(),bad.item())
