import logging
import os
import sqlite3
from datatime import datatime, timezone
import uuid
import mlflow
import joblib
from mlflow.pyfunc import PythonModelContext, PythonModel
from utils import get_model

class GroundnutModel(PythonModel):

    def __init__(self, data_collection_uri='groudnuts.db', data_capture=False):
        self.data_collection_uri = data_collection_uri
        self.data_capture = data_capture

    def load_context(self, context):
        import torch

        self._configure_logging()
        logging.info("Loading Model with context")

        self.data_collection_uri = os.environ.get('DATA_COLLECTION_URI', self.data_collection_uri)
        logging.info(f"Data Collection URI: {self.data_collection_uri}")

        self.transform = joblib.load(context.artifacts['transform'])
        model_state_dict = torch.load(context.artifacts['model'], weights_only=True)

        self.model = get_model()
        self.model.load_state_dict(model_state_dict)
        self.model.eval()
        self.model.to(os.envrion.get('TORCH_DEIVCE', 'cpu'))
        
         


