import logging
import os
import json

import numpy as np
import deepmistake
import deepmistake.utils as dm_utils

from .interfaces import Sample, IWSIVectorizer
from typing import List

class DMVectorizer(IWSIVectorizer):
    def __init__(self, ckpt_path:str, batch_size:int=16, device:str='cuda', cache_dir:str="cache/dm_cache", force_recompute:bool=False):
        self._model = deepmistake.DeepMistakeWiC(ckpt_path, device)
        self.batch_size = batch_size
        self.logger = logging.getLogger()
        self.logger.setLevel(logging.CRITICAL)
        self.cache_dir = os.path.join(cache_dir, ckpt_path.split('/')[-1])
        os.makedirs(self.cache_dir, exist_ok=True)
        self.force_recompute = force_recompute

    def predict(self, samples: List[Sample]) -> np.array:
        if os.path.exists(self.cache_dir + f'/{samples[0].lang}_{samples[0].lemma}.npy') and not self.force_recompute:
            res = np.load(self.cache_dir + f'/{samples[0].lang}_{samples[0].lemma}.npy')
            meta = json.load(open(self.cache_dir + f'/{samples[0].lang}_{samples[0].lemma}_meta.json'))
            if (
                len(meta) == len(samples)
                and all(m['context'] == s.context for m, s in zip(meta, samples))
                and all(m['begin'] == s.begin for m, s in zip(meta, samples))
                and all(m['end'] == s.end for m, s in zip(meta, samples))
            ):
                return res
            else:
                self.logger.warning(f'Cache for {samples[0].lang}_{samples[0].lemma} is corrupted, recomputing...')
        examples = list()
        for i in range(len(samples)):
            for j in range(len(samples)):
                if i < j:
                    examples.append(
                        dm_utils.Example(f'{i}.{j}', '',
                            samples[i].context, samples[j].context,
                            'F',
                            samples[i].begin, samples[i].end,
                            samples[j].begin, samples[j].end,
                            None, None, None
                        )
                    )
        scores, syns_preds = self._model.predict_examples(examples, log=self.logger, batch_size=self.batch_size)

        res = np.zeros((len(samples), len(samples)))
        c = 0
        for i in range(len(samples)):
            for j in range(len(samples)):
                if i < j:
                    res[i, j] = 1 - scores[c]
                    res[j, i] = res[i, j]
                    c += 1
        np.save(self.cache_dir + f'/{samples[0].lang}_{samples[0].lemma}.npy', res)
        meta = [{"lemma": sample.lemma, "context": sample.context, "begin": sample.begin, "end": sample.end} for sample in samples]
        with open(self.cache_dir + f'/{samples[0].lang}_{samples[0].lemma}_meta.json', 'w') as f:
            json.dump(meta, f)

        return res
