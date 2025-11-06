from metaflow import (FlowSpec, Parameter, current, card, environment, resources, project, pypi_base, step)
from utils import (FlowBase, get_model, get_packages, PYTHON, TRAINING_EPOCH, BATCH_SIZE, LEARNING_RATE)
import os, logging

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

    def k_fold_validation(self,):
        from sklearn.model_selection import KFold

        n_folds = KFold(n_splits=3, shuffle=True)
        folds = list(enumerate(n_folds.split(self.dataset)))
        
        self.next(self.train_fold, foreach='folds')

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


            model = get_model()
            model.to(self.device)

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
        self.next(self.evaluate)
    
    def evaluate(self,):




                           
