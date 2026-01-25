import os
import asyncio
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold
from PIL import Image
from io import BytesIO
from tenacity import retry, stop_after_attempt, wait_fixed
from tqdm.asyncio import tqdm_asyncio

def reduce_image_size(image, max_size_mb=5):
    """Recursively compress image until it is less than the specified size."""
    width, height = image.size
    while True:
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        size_mb = len(buffered.getvalue()) / (1024 * 1024)
        if size_mb <= max_size_mb:
            return image
        width = int(width * 0.9)
        height = int(height * 0.9)
        image = image.resize((width, height), Image.LANCZOS)

def load_and_process_image(image_input, max_size_mb=5):
    """Load image from path or use existing PIL object, and resize if necessary."""
    if isinstance(image_input, str):
        image = Image.open(image_input)
    else:
        image = image_input
    image = image.convert("RGB")
    
    # Check size and reduce if necessary
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    size_mb = len(buffered.getvalue()) / (1024 * 1024)
    
    if size_mb > max_size_mb:
        image = reduce_image_size(image, max_size_mb)
    return image

def before_retry_fn(retry_state):
    if retry_state.attempt_number % 2 == 0:
        print(f"Retrying Gemini API call. Attempt #{retry_state.attempt_number}, {retry_state}")

def log_retry_error(retry_state):
    exception = retry_state.outcome.exception()
    print(f"Original error: {exception}")
    return exception

class GeminiLLM:
    def __init__(self, model_path, args) -> None:
        self.model_name = model_path  # e.g., "gemini-2.5-flash" or "gemini-1.5-flash"
        
        # Configure API Key
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Environment variable 'GEMINI_API_KEY' is not set.")
        genai.configure(api_key=api_key)

        self.temperature = args.temperature
        self.top_p = args.top_p
        self.max_tokens = args.max_new_tokens
        
        # Default generation config
        # self.generation_config = genai.types.GenerationConfig(
        #     temperature=self.temperature,
        #     top_p=self.top_p,
        #     max_output_tokens=self.max_tokens
        # )
        self.generation_config = None
        
        # Safety settings - Block few to none for evaluation purposes
        self.safety_settings = {
            HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
        }

    def process_messages(self, messages):
        """
        Converts the dictionary message format to Gemini's content list.
        Gemini accepts [text, image, text, ...] sequence.
        """
        content_parts = []
        
        # Handle inputs
        imgs = []
        if "image" in messages:
            imgs.append(load_and_process_image(messages["image"]))
        elif "images" in messages:
            for img in messages["images"]:
                imgs.append(load_and_process_image(img))
        
        # Construct content: Images first, then text (common practice for VQA)
        # You can adjust order if specific benchmark requires it
        content_parts.extend(imgs)
        
        text_prompt = messages["prompt"]
        if "system" in messages:
            # Prepend system prompt to user prompt if per-call system instruction isn't used
            text_prompt = f"{messages['system']}\n\n{text_prompt}"
            
        content_parts.append(text_prompt)
        
        return content_parts

    @retry(wait=wait_fixed(10), stop=stop_after_attempt(20), before=before_retry_fn, retry_error_callback=log_retry_error)
    def response(self, messages, **kwargs):
        content = self.process_messages(messages)
        
        # Instantiate model object (lightweight)
        model = genai.GenerativeModel(
            model_name=kwargs.get("model", self.model_name),
            safety_settings=self.safety_settings
        )
        
        response = model.generate_content(
            content, 
            generation_config=self.generation_config
        )
        return response.text

    @retry(wait=wait_fixed(20), stop=stop_after_attempt(20), before=before_retry_fn, retry_error_callback=log_retry_error)
    async def response_async(self, messages, **kwargs):
        content = self.process_messages(messages)
        
        model = genai.GenerativeModel(
            model_name=kwargs.get("model", self.model_name),
            safety_settings=self.safety_settings
        )
        
        # Use async generation
        response = await model.generate_content_async(
            content, 
            generation_config=self.generation_config
        )
        return response.text

    async def deal_tasks(self, tasks, max_concurrent_tasks=10):
        semaphore = asyncio.Semaphore(max_concurrent_tasks)

        async def sem_task(task):
            async with semaphore:
                return await task

        sem_tasks = [sem_task(task) for task in tasks]
        results = []
        
        for coro in tqdm_asyncio.as_completed(sem_tasks, total=len(sem_tasks)):
            try:
                result = await coro
                results.append(result)
            except Exception as e:
                print(f"Task failed: {e}")
                results.append(("", -1)) # Handle failure appropriately

        return results

    def generate_output(self, messages):
        try:
            response = self.response(messages)
        except Exception as e:
            print(f"get response failed: {e}")
            response = ""
        return response

    async def generate_output_async(self, messages, idx):
        try:
            response = await self.response_async(messages)
            if not isinstance(response, str):
                response = ""
        except Exception as e:
            print(f"response failed for idx {idx}: {e}")
            response = ""
        return response, idx

    def generate_outputs(self, messages_list):
        tasks = []
        for idx, messages in enumerate(messages_list):
            tasks.append(self.generate_output_async(messages, idx))
            
        # Run async tasks
        results_with_idx = asyncio.run(self.deal_tasks(tasks))
        
        # Sort by index to maintain order
        results_with_idx = sorted(results_with_idx, key=lambda x: x[1])
        results = [result[0] for result in results_with_idx]
        return results