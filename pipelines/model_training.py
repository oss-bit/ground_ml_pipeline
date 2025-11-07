from metaflow import (FlowSpec, Parameter, current, card, environment, resources, project, pypi_base, step)
from utils import (FlowBase, get_model, get_accuracy, get_packages, PYTHON, TRAINING_EPOCH, BATCH_SIZE, LEARNING_RATE, MAIN_TRAINING_EPOCH)
import os, logging
from pathlib import Path

@project(name='groundnut')
@pypi_base(python=PYTHON,
           packages=get_packages('scikit-learn',
                                 'torch',
                                 'torchvision',
                                 'requests',
                                 'python-donenv',
                                 'evidently',
                                 'mlflow',
                                 'boto3',)
           )
class Trainig(FlowSpec, FlowBase):
    """ This pipeline trains and evaluates the model"""

    accuracy = Parameter('accuracy', help='the accuracy threshold to register a model', default=0.7)
    device = Parameter('device', help='the device to run the training on either cpu or gpu', default='cpu')
    
    @card
    @environment(vars={'MLFLOW_TRACKING_URI': os.get_env('MLFLOW_TRACKING_URI',  "http://127.0.0.1:5000")
        })
    @step
    def start(self):
        import mlflow

        self.mlflow_tracking_uri = os.getenv('MLFLOW_TRACKING_URI')
        mlflow.set_tracking_uri(self.mlflow_tracking_uri)
        logging.info('MLFLOW TRACKING URI: %s', self.mlflow_tracking_uri)

        self.mode = 'production' if current.is_production else 'development'
        logging.info('flows running %s mode', self.mode)

        self.data = self.load_dataset()
        try:
            flow_run = mlflow.start_run(run_name=current.run_di)
            self.mlflow_runid = flow_run.info.run_id
        except Exception as e:
            raise RuntimeError(f'Unable to start run with url {self.mlflow_tracking_uri}') from e

        self.next(self.k_fold_validation, self.full_train)
    
    @card
    @step
    def k_fold_validation(self,):
        from sklearn.model_selection import KFold

        n_folds = KFold(n_splits=3, shuffle=True)
        folds = list(enumerate(n_folds.split(self.dataset)))
        
        self.next(self.train_fold, foreach='folds')
    
    @card
    @step
    def train_fold(self,):
        from torch.utils.data import DataLoader, Subset
        import torch.optim as optim
        import torch.nn as nn
        import mlflow

        mlflow.set_tracking_uri(self.mlflow_tracking_uri)


        self.fold, (self.train_ids, self.test_ids) = self.inputs
        logging.info("training with fold %d ", self.fold)
        
        with (mlflow.start_run(run_id=current.run_id), mlflow.start_run(run_name=f'cross_validation_fold_{self.fold}', nested=True)) as run:

            self.mlflow_fold_run = run.info.run_id
            mlflow.autolog(log_models=False)


            self.model = get_model()
            self.model.to(self.device)

            self.train_data = Subset(self.data, self.train_ids)
            self.train_loader = DataLoader(self.train, batch_size=BATCH_SIZE, shuffle=True)

            self.criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

            for epoch in range(TRAINING_EPOCH):
                model.train()
                
                for i, (inputs, labels) in enumerate(train_loader):
                    optimizer.zero_grad()
                    predictions = model(inputs)

                    loss = self.criterion(predictions, labels)
                    loss.backward()

                    optimizer.step()
        self.next(self.evaluate_fold)

    @card
    @step
    def evaluate_fold(self,):
        import mlflow
        import torch

        logging.info(f'Started evaluation for fold {self.fold}')
        running_loss = []
        running_acc = []
        self.test_data = Subset(self.data, self.test_ids)
        self.test_loader = DataLoader(self.test_data, batch_size=BATCH_SIZE, shuffle=True)

        wth torch.no_grad() :
            self.model.eval()
            for i, (inputs, labels) in enumerate(self.test_loader):
                predictions = model(inputs)

                loss = self.criterion(predictions, lables)
                running_loss.append(loss.item())
                acc = get_accuracy(predictions, lable)  
                running_acc.append(acc)
        self.loss = sum(running_loss)/len(running_loss)
        self.acc = sum(running_acc)/len(running_acc)

        logging.info(f"ford {self.fold) -loss {loss} - accuracy {acc}")
        mlflow.set_tracking_uri(self.mlflow_tracking_uri)
        with mlflow.start_run(run_id=self.mlflow_fold_run):
            mlflow.log_metric({
                "test_loss": self.loss,
                "test_acc": self.acc,
                },)
        self.next(self.evaluate_model)
    
    @card
    @step
    def evaluate_model(self, inputs):
        import mlflow
        import numpy as np

        self.merge_artifacts(inputs, include=['mlflow_tracking_uri','mlflow_runid' ))
        full_metrics = [[i.loss, i.acc] for i in inputs]
        
        self.acc, self.loss = np.mean(full_metrics, axis=0)
        self.acc_std, self.loss_std = np.std(metrics, axis0)
        
        mlflow.set_tracking_uri(self.mlflow_tracking_uri)
        with mlflow.start_run(run_id=self.mlflow_runid):
            mlflow.metrics({
                "cross_validation_accuracy": self.acc,
                "cross_validation_accuracy_std": self.acc_std,
                "cross_validation_loss": self.loss,
                "cross_validation_loss_std": self.loss_std,
                })
        self.next(self.register_model)
        
    @card
    @step 
    def full_train(self,):
        from torch.nn import CrossEntropyLoss
        import torch.optim as optim
        import mlflow
        from torch.utils.data import DataLoader, random_split

        train_split = int(0.8*len(self.data))
        test_split = len(self.data) - train_split

        self.dataloader = DataLoader(self.data, batch_size=BATCH_SIZE, shuffle=True)
        self.model = get_model()
        self.model.to(self.device)
        criterion = CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=LEARNING_RATE)
        mlflow.set_tracking_uri(self.mlflow_tracking_uri)

        with mlflow.start_run(self.mlflow_runid):
            mlflow.autolog(log_models=False)

            for epoch in range(MAIN_TRAINING_EPOCH):
                for i, (inputs, labels) in enumerate(self.dataloader): 
                    optimizer.zero_grad()
                    predictions = self.model(inputs)
                    loss = criterion(predictions, labels)
                    loss.backward()
                    optimizer.step()
            mlflow.log_metrics({
                            "training_epoch": MAIN_TRAINING_EPOCH,
                            "bactch_size": BATCH_SIZE,
                            })
        self.next(self.register_model)

    @card
    @step
    def register_model(self,):
        import mlflow, tempfile

        self.merge_artifacts(inputs)
        if self.acc >= self.accuracy:
            logging.info("Registering Model")
            with (mlflow.start_run(run_id=self.mlflow_runid), tempfile.TemporaryDirectory() as directory):
                mlflow.pytorch.log_model(

                        )

    @step
    def end(self,):
        logging.info("the pipeline has successfully finished executing")

    def _get_model_artifacts(self, directory):
        import joblib
        import torch
        from torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1.transforms as transform

        model_path = (Path(directory) / "model_weights.pth").as_posix()
        torch.save(self.model.state_dict(), model_path)
        tr = transform()

        transform_path = (Path(directory) / "transforms.joblib")as_posi()
        joblib.dump(tr,transform_path)

        return { "model_path": model_path,
                 "transform_path": transform_path
                }

    def _get_model_signature(self,):
        from mlflow.models import ModelSignature, infer_signature
        from mlflow.types.schema import Schema,TensorSpec
        import numpy as np

        input_schema = Schema([TensorSpec(np.dtype(np.float32),(-1, 3, 224, 224),name='images')])
        output_schema = Schema([TensorSpec(np.dtype(np.floa32), (-1,3))])
        signature = ModelSignature(inputs=input_schema, outputs=output_schema)
        return signature
    

    def _get_pip_requirements(self,):
        return [ f'{package}=={version}' for package, version in packages('torch','torchvision',).items()]




