-- Índice HNSW para los vectores de gemini-embedding-2 recortados a 768 dimensiones (embeddings por API:
-- la API en producción no carga el modelo local, que no entra en la RAM del plan gratuito de Render).
-- Conviven con los de embeddinggemma en la misma tabla: cada búsqueda filtra por modelo y usa su índice.
-- 768 y no los 3072 por defecto: HNSW de pgvector admite hasta 2000 dimensiones con el tipo vector, y
-- Google recomienda 768 entre los tamaños recortados (el modelo se entrenó con Matryoshka para eso).
CREATE INDEX chunk_embeddings_gemini2_768_hnsw ON chunk_embeddings
    USING hnsw ((embedding::vector(768)) vector_cosine_ops)
    WHERE model = 'gemini-embedding-2:768';
