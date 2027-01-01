import { useRef } from "react";

import {
    BrainCircuit,
    FileText,
    Files,
    Plus,
    Upload,
    Trash2,
    LoaderCircle
} from "lucide-react";

import type { IndexedDocument } from "../types";


interface SidebarProps {
    documents: IndexedDocument[];
    selectedDocument: string | null;
    uploading: boolean;
    busy: boolean;
    onUpload: (file: File) => void;
    onSelect: (id: string | null) => void;
    onDelete: (id: string) => void;
    onNewChat: () => void;
}


export default function Sidebar({
    documents,
    selectedDocument,
    uploading,
    busy,
    onUpload,
    onSelect,
    onDelete,
    onNewChat
}: SidebarProps) {

    const fileInput = useRef<HTMLInputElement>(null);

    return (

        <aside className="sidebar">

            <div className="brand">
                <BrainCircuit size={28} />

                <div>
                    <h2>Multimodal RAG</h2>
                    <small>Document Intelligence</small>
                </div>
            </div>

            <button
                className="primary-button"
                onClick={onNewChat}
                disabled={busy}
            >
                <Plus size={18} />
                New chat
            </button>

            <div className="section-label">
                DOCUMENTS
            </div>

            <input
                ref={fileInput}
                type="file"
                accept=".pdf,.docx,.txt"
                hidden
                onChange={(event) => {

                    const file = event.target.files?.[0];

                    if (file) onUpload(file);

                    event.target.value = "";
                }}
            />

            <button
                className="upload-button"
                disabled={busy}
                onClick={() => fileInput.current?.click()}
            >
                {uploading ? (
                    <LoaderCircle
                        className="spin"
                        size={22}
                    />
                ) : (
                    <Upload size={22} />
                )}

                <span>
                    {uploading
                        ? "Indexing document..."
                        : "Upload document"}
                </span>

                <small>PDF, DOCX, TXT · Max 20 MB</small>
            </button>

            <button
                className={`document-item ${
                    selectedDocument === null
                        ? "selected"
                        : ""
                }`}
                disabled={busy}
                onClick={() => onSelect(null)}
            >
                <Files size={18} />
                All documents
            </button>

            <div className="document-list">

                {documents.map((document) => (

                    <div
                        key={document.document_id}
                        className={`document-row ${
                            selectedDocument ===
                            document.document_id
                                ? "selected"
                                : ""
                        }`}
                    >

                        <button
                            className="document-item"
                            disabled={busy}
                            onClick={() =>
                                onSelect(document.document_id)
                            }
                        >
                            <FileText size={18} />

                            <div className="document-info">
                                <span>{document.source}</span>

                                <small>
                                    {document.text_chunks} text ·{" "}
                                    {document.image_chunks} images
                                </small>
                            </div>
                        </button>

                        <button
                            className="icon-button delete-button"
                            title="Delete document"
                            aria-label={`Delete ${document.source}`}
                            disabled={busy}
                            onClick={() =>
                                onDelete(document.document_id)
                            }
                        >
                            <Trash2 size={16} />
                        </button>

                    </div>
                ))}

                {documents.length === 0 && (
                    <small className="muted">
                        No indexed documents.
                    </small>
                )}

            </div>

            <div className="sidebar-footer">
                <small>MiniLM · CLIP · Qdrant</small>
                <small>Hybrid retrieval · Gemini</small>
            </div>

        </aside>
    );
}