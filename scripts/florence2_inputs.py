"""Respect Florence-2's shared encoder budget using its official processor."""
def prepare_inputs(processor, image, prompt, max_context=1024):
    inputs = processor(text=prompt, images=image, return_tensors='pt')
    original_tokens = inputs['input_ids'].shape[-1]
    image_tokens = processor.image_seq_length
    if max_context <= image_tokens:
        raise ValueError('Encoder context leaves no room for text')
    if original_tokens + image_tokens > max_context:
        # Official processing_florence2.__call__ subtracts image_seq_length
        # from max_length before passing it to the tokenizer.
        inputs = processor(text=prompt, images=image, return_tensors='pt',
                           truncation=True, max_length=max_context)
    used_tokens = inputs['input_ids'].shape[-1]
    if used_tokens + image_tokens > max_context:
        raise ValueError('Florence-2 processor exceeded the shared encoder budget')
    return inputs, dict(original_text_tokens=original_tokens, input_text_tokens=used_tokens,
                       image_tokens=image_tokens, encoder_max_tokens=max_context,
                       text_truncated=used_tokens < original_tokens)
