"""History-conditioned cost head; the action is still obtained from the QP."""
import torch
from torch import nn
from antmaze_ac.rl.push_task_ff_centered_kmpc_actor import FFCenteredPushKMPCTanhGaussianActor


class PreviousActionPushKMPCActor(FFCenteredPushKMPCTanhGaussianActor):
    def distribution(self, lifted_state, previous_action=None):
        if previous_action is None:
            raise ValueError('History-conditioned KMPC requires the applied previous action')
        context=torch.cat((lifted_state,previous_action/self.action_limit),dim=-1)
        return super().distribution(context)

    def _terms(self, context):
        lifted=context[...,:self.koopman.lifted_dim]
        physical,_=self.koopman.split_lifted(lifted)
        batch=context.shape[:-1]
        raw=self.controller(context).reshape(*batch,self.horizon,self.physical_dim*2+self.action_dim)
        raw_q=torch.tanh(raw[...,:self.physical_dim])
        raw_q=raw_q-raw_q.mean(dim=-1,keepdim=True)
        q_state=torch.exp(self.quadratic_log_scale*raw_q)*self.base_state_q
        delta_d=self.state_center_correction_scale*torch.tanh(raw[...,self.physical_dim:2*self.physical_dim])
        d_action=self.action_center_correction_scale*torch.tanh(raw[...,2*self.physical_dim:])
        nominal=self._nominal_state(physical).reshape(*batch,self.horizon,self.physical_dim)
        return physical,q_state,nominal,nominal+delta_d,d_action


def enable_previous_action(actor):
    if isinstance(actor,PreviousActionPushKMPCActor): return
    if not isinstance(actor,FFCenteredPushKMPCTanhGaussianActor):
        raise TypeError('Previous-action experiment currently supports the FF-centred KMPC actor')
    original=actor.controller[0]
    expanded=nn.Linear(original.in_features+18,original.out_features).to(original.weight)
    with torch.no_grad():
        expanded.weight.zero_()
        expanded.weight[:,:original.in_features].copy_(original.weight)
        expanded.bias.copy_(original.bias)
    actor.controller[0]=expanded
    actor.__class__=PreviousActionPushKMPCActor
