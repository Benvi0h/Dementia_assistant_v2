from RAG.config_models import AppConfig, ElasticsearchConfig, VectorStoreConfig, EmbeddingConfig, InferenceConfig, LLMConfig
from RAG.Services import ApplicationContainer

from RAG.Resources.resource_manager import settings
from huggingface_hub import login
import os

login(token = settings.huggingface.token)

filelist = [os.path.join("./RAG/PDFdir",file) for file in os.listdir("./RAG/PDFdir")]
print(f"Filelist : {filelist}")

app_config = AppConfig(
    elasticsearch=ElasticsearchConfig(
        url=settings.elastic_search.url,
    ),
    vector_store=VectorStoreConfig(
        index=settings.vector_store_config.index,
        text_field=settings.vector_store_config.text_field,
        vector_field=settings.vector_store_config.vector_field,
        batch_size=settings.vector_store_config.batch_size,
        distance_strategy=settings.vector_store_config.distance_strategy,
    ),
    embedding=EmbeddingConfig(
        model_name=settings.inference_service.embedding_model,
        token=settings.huggingface.token,
    ),
    inference=InferenceConfig(
        node_post_processor=settings.inference_service.node_post_processor,
    ),
    llm=LLMConfig(
        model=settings.llm_config.model,
        temperature=settings.llm_config.temperature,
        num_predict=settings.llm_config.num_predict,
    ),
    file_list = filelist,
    index_configs = [],
)

application = ApplicationContainer()
print(app_config.model_dump())
application.config.from_dict(app_config.model_dump())

application.infrastructure()

document_service = application.document_service()
document_service.connect_to_db()
document_service.create_indices()
#document_service.update_index_store(index = "patient_fam_memories")

inference_service = application.inference_service()
inference_service.create_injestion_pipeline()
inference_service.injest_data()
print(inference_service.query_vector_store("Parallel processing."))
