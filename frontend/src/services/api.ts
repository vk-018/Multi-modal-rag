import type {
    IndexedDocument,
    ChatRequest,
    ChatResponse
} from "../types";


export const API_URL = (
    import.meta.env.VITE_API_URL ||
    "http://127.0.0.1:8000"
).replace(/\/$/, "");


async function request<T>(
    endpoint: string,
    options?: RequestInit
): Promise<T> {

    const response = await fetch(
        `${API_URL}${endpoint}`,
        options
    );

    if (!response.ok) {

        const error = await response
            .json()
            .catch(() => null);

        throw new Error(
            typeof error?.detail === "string"
                ? error.detail
                : `Request failed: ${response.status}`
        );
    }

    return response.json() as Promise<T>;
}


export const api = {

    health: () =>
        request<{ status: string }>("/health"),


    getDocuments: async () => {

        const response = await request<{
            documents: IndexedDocument[];
        }>("/documents");

        return response.documents;
    },


    uploadDocument: (file: File) => {

        const formData = new FormData();

        formData.append("file", file);

        return request<unknown>(
            "/documents/upload",
            {
                method: "POST",
                body: formData
            }
        );
    },


    deleteDocument: (documentId: string) =>

        request<{ message: string }>(
            `/documents/${encodeURIComponent(documentId)}`,
            {
                method: "DELETE"
            }
        ),


    chat: (payload: ChatRequest) =>

        request<ChatResponse>(
            "/chat",
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify(payload)
            }
        ),


    clearSession: (sessionId: string) =>

        request<{ message: string }>(
            `/chat/${encodeURIComponent(sessionId)}`,
            {
                method: "DELETE"
            }
        )
};