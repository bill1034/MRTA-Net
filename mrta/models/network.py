from torch import nn
from .emcad_primary import EMCADPrimary
from .cnn_complement import CNNComplement
from .evidential import evidence
from mrta.training.entropic_ot import EntropicOT

class MRTANet(nn.Module):
    def __init__(self,source_root,weights,primary_only=False,num_labels=1):
        super().__init__()
        self.num_labels=num_labels
        self.primary=EMCADPrimary(source_root,weights,num_labels)
        if not primary_only:
            self.complement=CNNComplement(source_root,num_labels)
            self.alignment=EntropicOT()

    def forward(self,image):
        return {'primary':self.primary(image),'complement':self.complement(image)}

    def predict(self,image):
        logits=self.primary(image)['logits'][-1]
        b,_,h,w=logits.shape
        grouped=logits.reshape(b,self.num_labels,2,h,w).flatten(0,1)
        probability=evidence(grouped)[1][:,1:2]
        return probability.reshape(b,self.num_labels,h,w)
