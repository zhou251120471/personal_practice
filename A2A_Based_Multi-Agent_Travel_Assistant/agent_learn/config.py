from pydantic_settings import BaseSettings
from pydantic import Field


class Config(BaseSettings):
    base_url: str = Field(default="https://dashscope.aliyuncs.com/compatible-mode/v1", alias="BASE_URL")
    api_key: str = Field(default="", alias="DASHSCOPE_API_KEY")
    model_name: str = Field(default="qwen-plus", alias="MODEL_NAME")

    ollama_base_url: str = Field(default="http://127.0.0.1:11434/v1", alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="qwen3.5:4b", alias="OLLAMA_MODEL")
    ollama_api_key: str = Field(default="ollama", alias="OLLAMA_API_KEY")

    embedding_name: str = Field(default="bge-m3:latest", alias="EMBEDDING_NAME")
    reporter_prompt_path: str = Field(default="prompts/report_prompt.txt", alias="REPORTER_PROMPT_PATH")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        populate_by_name = True


if __name__ == "__main__":
    conf = Config()
    print(f"base_url: {conf.base_url}")
    print(f"model_name: {conf.model_name}")
    print(f"api_key: {'*' * 8 if conf.api_key else '(空)'}")