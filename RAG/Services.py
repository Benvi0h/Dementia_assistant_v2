from dependency_injector import providers, containers
from RAG.Providers import InfrastructureContainer

from RAG.Inference.InferenceService import InferenceService

from RAG.DocumentStore.DocumentService import DocumentPutGetSevice

class ApplicationContainer(containers.DeclarativeContainer):
    config = providers.Configuration()

    infrastructure : providers.Container = providers.Container(
        InfrastructureContainer,
        config = config
    )

    document_service : providers.Factory[DocumentPutGetSevice] = providers.Factory(
        DocumentPutGetSevice,
        elastic_search_client = infrastructure.elastic_client,
        file_list = config.file_list ,
        model_config = config.model_config,
        index_configs = config.index_configs,
        loader = infrastructure.pdf_loader,
    )

    inference_service : providers.Factory[InferenceService] = providers.Factory(
        InferenceService,
        embedding_model = infrastructure.embed_model, 
        node_post_processor  = infrastructure.node_post_processor,
        vector_store  = infrastructure.vector_store,
        vector_index  = infrastructure.vector_index,
        elastic_search_client  = infrastructure.elastic_client,
        document_service=document_service
    )
