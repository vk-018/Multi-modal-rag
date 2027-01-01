import {
    useState,
    useEffect,
    useRef
} from "react";

import type { FormEvent } from "react";

import {
    Send,
    BrainCircuit,
    LoaderCircle,
    AlertCircle,
    X
} from "lucide-react";

import Sidebar from "./components/Sidebar";
import ChatMessage from "./components/ChatMessage";

import { api } from "./services/api";

import type {
    IndexedDocument,
    Message
} from "./types";

import "./App.css";


function App() {

    const [documents, setDocuments] =
        useState<IndexedDocument[]>([]);

    const [selectedDocument, setSelectedDocument] =
        useState<string | null>(null);

    const [sessionId, setSessionId] =
        useState<string | null>(null);

    const [messages, setMessages] =
        useState<Message[]>([]);

    const [query, setQuery] = useState("");

    const [loading, setLoading] = useState(false);

    const [uploading, setUploading] = useState(false);

    const [managing, setManaging] = useState(false);

    const [connected, setConnected] = useState(false);

    const [error, setError] = useState("");

    const bottomRef = useRef<HTMLDivElement>(null);

    const busy = loading || uploading || managing;


    async function refreshDocuments() {

        const result = await api.getDocuments();

        setDocuments(result);
    }


    function showError(error: unknown) {

        setError(
            error instanceof Error
                ? error.message
                : "Something went wrong"
        );
    }


    // Check backend connectivity on startup.
    useEffect(() => {

        async function initialize() {

            try {

                await api.health();

                setConnected(true);

                await refreshDocuments();

            } catch (error) {

                showError(error);
            }
        }

        void initialize();

    }, []);


    // Automatically scroll to the latest message.
    useEffect(() => {

        bottomRef.current?.scrollIntoView({
            behavior: "smooth"
        });

    }, [messages, loading]);


    async function resetConversation() {

        if (sessionId) {

            await api.clearSession(sessionId);
        }

        setSessionId(null);

        setMessages([]);

        setQuery("");
    }


    async function handleNewChat() {

        if (busy) return;

        setManaging(true);

        setError("");

        try {

            await resetConversation();

        } catch (error) {

            // A restarted backend may have lost the session.
            setSessionId(null);
            setMessages([]);
            setQuery("");

            showError(error);

        } finally {

            setManaging(false);
        }
    }


    async function handleSelectDocument(
        documentId: string | null
    ) {

        if (
            busy ||
            selectedDocument === documentId
        ) return;

        setManaging(true);

        setError("");

        try {

            await resetConversation();

            setSelectedDocument(documentId);

        } catch (error) {

            setSessionId(null);
            setMessages([]);
            setQuery("");
            setSelectedDocument(documentId);

            showError(error);

        } finally {

            setManaging(false);
        }
    }


    async function handleUpload(file: File) {

        if (busy) return;

        if (file.size > 20 * 1024 * 1024) {

            setError("Maximum file size is 20 MB.");

            return;
        }

        setUploading(true);

        setError("");

        try {

            await api.uploadDocument(file);

            await refreshDocuments();

        } catch (error) {

            showError(error);

        } finally {

            setUploading(false);
        }
    }


    async function handleDelete(documentId: string) {

        if (busy) return;

        if (!window.confirm("Delete this document?")) {

            return;
        }

        setManaging(true);

        setError("");

        try {

            await api.deleteDocument(documentId);

            // The backend clears all sessions on deletion.
            setSessionId(null);

            setMessages([]);

            setQuery("");

            if (selectedDocument === documentId) {

                setSelectedDocument(null);
            }

            await refreshDocuments();

        } catch (error) {

            showError(error);

        } finally {

            setManaging(false);
        }
    }


    async function handleSend(event: FormEvent) {

        event.preventDefault();

        const question = query.trim();

        if (!question || busy) return;

        setLoading(true);

        setError("");

        setQuery("");

        const userMessage: Message = {
            id: crypto.randomUUID(),
            role: "user",
            content: question
        };

        setMessages(previous => [
            ...previous,
            userMessage
        ]);

        try {

            const result = await api.chat({

                query: question,

                session_id: sessionId || undefined,

                document_id:
                    selectedDocument || undefined,

                top_k: 5,

                image_top_k: 3
            });

            setSessionId(result.session_id);

            const assistantMessage: Message = {
                id: crypto.randomUUID(),
                role: "assistant",
                content: result.answer,
                citations: result.citations,
                duration: result.duration_seconds
            };

            setMessages(previous => [
                ...previous,
                assistantMessage
            ]);

        } catch (error) {

            showError(error);

            // Restore the question so it can be retried.
            setQuery(question);

            setMessages(previous =>
                previous.filter(
                    message => message.id !== userMessage.id
                )
            );

        } finally {

            setLoading(false);
        }
    }


    const activeDocument = documents.find(
        document =>
            document.document_id === selectedDocument
    );


    return (

        <div className="app-layout">

            <Sidebar
                documents={documents}
                selectedDocument={selectedDocument}
                uploading={uploading}
                busy={busy}
                onUpload={handleUpload}
                onSelect={handleSelectDocument}
                onDelete={handleDelete}
                onNewChat={handleNewChat}
            />

            <main className="chat-panel">

                <header className="chat-header">

                    <div>
                        <h3>
                            {activeDocument?.source ||
                                "All documents"}
                        </h3>

                        <small>
                            Conversational multimodal RAG
                        </small>
                    </div>

                    <div className="connection-status">

                        <span
                            className={`status-dot ${
                                connected ? "online" : ""
                            }`}
                        />

                        {connected
                            ? "API connected"
                            : "API unavailable"}
                    </div>

                </header>

                {error && (

                    <div className="error-banner">

                        <AlertCircle size={18} />

                        <span>{error}</span>

                        <button
                            className="icon-button"
                            onClick={() => setError("")}
                            aria-label="Dismiss error"
                        >
                            <X size={17} />
                        </button>

                    </div>

                )}

                <section className="messages">

                    {messages.length === 0 && (

                        <div className="empty-state">

                            <BrainCircuit size={52} />

                            <h1>Chat with your documents</h1>

                            <p>
                                Ask questions about text, tables,
                                diagrams and images.
                            </p>

                            <div className="suggestions">

                                {[
                                    "Summarize the document",
                                    "What are the key findings?",
                                    "Explain the diagrams"
                                ].map(suggestion => (

                                    <button
                                        key={suggestion}
                                        disabled={busy}
                                        onClick={() =>
                                            setQuery(suggestion)
                                        }
                                    >
                                        {suggestion}
                                    </button>

                                ))}

                            </div>

                        </div>

                    )}

                    {messages.map(message => (

                        <ChatMessage
                            key={message.id}
                            message={message}
                        />

                    ))}

                    {loading && (

                        <div className="loading-message">

                            <LoaderCircle
                                size={20}
                                className="spin"
                            />

                            Retrieving evidence and generating answer...

                        </div>

                    )}

                    <div ref={bottomRef} />

                </section>

                <div className="composer-wrapper">

                    <form
                        className="composer"
                        onSubmit={handleSend}
                    >

                        <textarea
                            value={query}
                            placeholder="Ask your documents..."
                            maxLength={4000}
                            rows={2}
                            disabled={busy}
                            onChange={event =>
                                setQuery(event.target.value)
                            }
                            onKeyDown={event => {

                                if (
                                    event.key === "Enter" &&
                                    !event.shiftKey &&
                                    !event.nativeEvent.isComposing
                                ) {

                                    event.preventDefault();

                                    event.currentTarget.form
                                        ?.requestSubmit();
                                }
                            }}
                        />

                        <button
                            className="send-button"
                            type="submit"
                            aria-label="Send message"
                            disabled={
                                busy ||
                                !query.trim() ||
                                documents.length === 0
                            }
                        >
                            {loading
                                ? <LoaderCircle className="spin" />
                                : <Send size={20} />
                            }
                        </button>

                    </form>

                    <small className="composer-caption">
                        Answers are generated from retrieved document evidence.
                    </small>

                </div>

            </main>

        </div>
    );
}


export default App;