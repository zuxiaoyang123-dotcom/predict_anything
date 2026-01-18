
from .nn_preprocessor import NNPreprocessor
from .prophet_preprocessor import ProphetPreprocessor
from .autoformer_preprocessor import AutoformerPreprocessor
from .grulgb_preprocessor import GruLgbPreprocessor
from .eseq2seq_preprocessor import ESeqseqPreprocessor
from .ori_informer_preprocessor import OriInformerPreprocessor




class PreprocessorFactory:

    @classmethod
    def get_preprocessor(cls, algorithm_type: str,task_id = None):
        if task_id:
            config_path = f'{task_id}_{algorithm_type}'
        else:
            config_path = algorithm_type
        _preprocessors = {
            "prophet": "ProphetPreprocessor(algorithm_name=config_path)",
            "rnn": "NNPreprocessor(algorithm_name=config_path)",
            "gru": "NNPreprocessor(algorithm_name=config_path)",
            "lstm": "NNPreprocessor(algorithm_name=config_path)",
            "tcn_gru": "NNPreprocessor(algorithm_name=config_path)",
            "seq2seq": "NNPreprocessor(algorithm_name=config_path)",
            "informer": "NNPreprocessor(algorithm_name=config_path)",
            "autoformer": "AutoformerPreprocessor(algorithm_name=config_path)",
            "gru_lgb":"GruLgbPreprocessor(algorithm_name=config_path)",
            "eseq2seq": "ESeqseqPreprocessor(algorithm_name=config_path)",
            "ori_informer": "OriInformerPreprocessor(algorithm_name=config_path)"
            # "xgboost": "TabularPreprocessor()"
        }


        return eval(_preprocessors[algorithm_type])