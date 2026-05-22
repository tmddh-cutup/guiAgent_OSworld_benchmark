class BaseVLM:
    def generate(self, image_path: str, prompt: str, max_new_tokens: int = 256) -> str:
        raise NotImplementedError
    
    def generate_multi(
        self,
        before_image: str,
        after_image: str,
        prompt: str,
        max_new_tokens: int = 256,
    ) -> str:
        raise NotImplementedError
