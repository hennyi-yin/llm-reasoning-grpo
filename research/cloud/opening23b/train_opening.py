"""Isolated candidate. Run beside the frozen repository with its environment.
Only executed as a training entry point on the authorized GCP GPU.
"""
class SkipOpening:
    def __init__(self, collate, eos):
        self.collate = collate
        self.eos = eos
        self.reported = False

    def __call__(self, features):
        batch = self.collate(features)
        labels = batch['labels']
        keep = labels.ne(-100)
        if labels.ndim != 2 or labels.shape != batch['input_ids'].shape:
            raise ValueError('Expected original unpacked SFT labels.')
        if not (keep.sum(1) > 8).all() or keep[:,0].any():
            raise ValueError('Need prompt masking and more than eight reply tokens.')
        if not (labels[keep] == batch['input_ids'][keep]).all():
            raise ValueError('Unexpected teacher targets.')
        ignore = keep & (keep.long().cumsum(1) <= 8)
        new = labels.masked_fill(ignore, -100)
        if not (new.eq(self.eos).sum(1) == 1).all():
            raise ValueError('Missing or duplicated end-of-message token.')
        if not ((labels != new).sum(1) == 8).all():
            raise ValueError('Unexpected number of suppressed labels.')
        batch['labels'] = new
        if not self.reported:
            print('Opening audit', int(keep.sum()), int(new.ne(-100).sum()), 'EOS retained')
            self.reported = True
        return batch


def main():
    import torch, trl
    from src import train_sft
    from src.training import assert_grpo_pair
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Requires BF16 on GCP.')
    assert_grpo_pair()
    original = trl.SFTTrainer

    class Trainer(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.args.packing or not self.args.completion_only_loss:
                raise ValueError('Use the original completion-only configuration.')
            eos = self.processing_class.convert_tokens_to_ids('<|im_end|>')
            if eos is None or eos != self.processing_class.eos_token_id:
                raise ValueError('Unexpected tokenizer.')
            self.data_collator = SkipOpening(self.data_collator, eos)
            from check_labels23 import verify
            verify(self)

    trl.SFTTrainer = Trainer
    try:
        train_sft.main()
    finally:
        trl.SFTTrainer = original


if __name__ == '__main__':
    main()
