from pathlib import Path

import torch
from torch.utils.data import Dataset, default_collate


class EvaluationDataset(Dataset):
    def __init__(self, dataset, name, expressions='first'):
        self.dataset = dataset
        self.name = name
        self.is_refer = hasattr(dataset, 'ref_ids') and hasattr(dataset, 'refer')
        self.indices = []
        self.multi_expression_refs = 0
        for index in range(len(dataset)):
            count = 1
            if self.is_refer:
                ref = dataset.refer.Refs[dataset.ref_ids[index]]
                count = len(ref['sentences'])
                if not count:
                    raise ValueError(f'Ref {dataset.ref_ids[index]} has no referring expression.')
                self.multi_expression_refs += int(count > 1)
            for sentence_index in range(count if expressions == 'all' and self.is_refer else 1):
                self.indices.append((index, sentence_index))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        base_index, sentence_index = self.indices[index]
        image, target, tokens, attention, prefix = self.dataset[base_index]
        metadata = {
            'sample_index': index, 'sample_id': f'{self.name}_{index:07d}',
            'source_index': base_index, 'image_id': '', 'ref_id': '', 'sentence_id': '',
            'sentence_index': sentence_index, 'sentence': '', 'model_text': '',
            'image_path': '', 'source_mask_path': '', 'category': '',
        }
        if self.is_refer:
            ref_id = self.dataset.ref_ids[base_index]
            ref = self.dataset.refer.Refs[ref_id]
            text = ref['sentences'][sentence_index]
            tokens = self.dataset.input_ids[base_index][sentence_index]
            attention = self.dataset.attention_masks[base_index][sentence_index]
            img = self.dataset.refer.Imgs[ref['image_id']]
            metadata.update(image_id=str(ref['image_id']), ref_id=str(ref_id),
                            sentence_id=str(text.get('sent_id', '')),
                            sentence=str(text['raw']),
                            image_path=str(Path(self.dataset.refer.IMAGE_DIR) / img['file_name']),
                            category=str(self.dataset.refer.Cats.get(ref.get('category_id'), '')))
        elif hasattr(self.dataset, 'imgs1'):
            path = str(self.dataset.imgs1[base_index])
            metadata.update(image_id=Path(path).stem, image_path=path,
                            source_mask_path=str(self.dataset.labels[base_index]),
                            sentence=str(self.dataset.sentences_raw[base_index]))
        else:
            metadata['sentence'] = str(prefix)
        ids = tokens.reshape(-1)[attention.reshape(-1).bool()].tolist()
        metadata['model_token_ids'] = ' '.join(str(token) for token in ids)
        metadata['model_token_count'] = len(ids)
        tokenizer = getattr(self.dataset, 'tokenizer', None)
        if tokenizer is not None and hasattr(tokenizer, 'decode'):
            metadata['model_text'] = tokenizer.decode(ids, skip_special_tokens=True)
        return image, target, tokens, attention, metadata


def collate_evaluation(samples):
    tensors = default_collate([sample[:4] for sample in samples])
    return (*tensors, [sample[4] for sample in samples])
