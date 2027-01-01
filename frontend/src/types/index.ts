export interface IndexedDocument {
    document_id: string;
    source: string;
    text_chunks: number;
    image_chunks: number;
}

export interface Citation {
    id: string;
    chunk_id: string;
    source: string | null;
    page: number | null;
    modality: "text" | "image";
    content_type: string | null;
    content: string;
    image_url: string | null;
}

export interface ChatRequest {
    query: string;
    session_id?: string;
    document_id?: string;
    top_k?: number;
    image_top_k?: number;
}

export interface ChatResponse {
    session_id: string;
    query: string;
    answer: string;
    citations: Citation[];
    invalid_citations: string[];
    duration_seconds: number;
}

export interface Message {
    id: string;
    role: "user" | "assistant";
    content: string;
    citations?: Citation[];
    duration?: number;
}