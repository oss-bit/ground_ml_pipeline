import logging
import logging.config
import sys
from metaflow import S3, IncludeFile, current

PYTHON = '3.12.3'
TRAINING_EPOCH = 10
BATCH_SIZE =  32

packages = {
        "torch":"2.6.0+cpu",
        "torchvision":"0.21.0+cpu",
        "scikit-lear":"1.6.1",
        "requests":"2.32.5",
        "mlflow":"3.5.0",
        "python-donenv":"1.1.1",
        "evidently":"0.7.15",
        "boto3":"1.40.55",
        }



class FlowBase:
    dataset = IncludeFile('groundnut', is_directory=True, default='../data/', help='a local of the groundnut dataset which will be included in the flow')


    def load_dataset(self,):
        from torchvision.datasets import ImageFolder

        if current.is_production:
            pass
        else:
            transform =  models.EfficientNet_B0_Weights.IMAGENET1K_V1.transforms()
            data = ImageFolder(self.dataset, transform=transform)
            logging.info("Loaded data with %d samples", len(data))
            return data
        
    
def get_model():
    import torchvision.models as models
    import torch.nn as nn
    
    model = models.efficientnet_b0(models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    num_classes = 3
    model.classifier = nn.Sequential(nn.Dropout(p=0.2, inplace=True),
                                     nn.Linear(model.classifier[1].in_features, num_classes))
    for param in model.parameters():
        param.requires_grad = False

    return model

def get_packages(*names):
    return {name:packages[name] for name in names if name in packages}

