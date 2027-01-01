import {
    Bot,
    User,
    FileText,
    Image as ImageIcon,
    Clock
} from "lucide-react";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import type { Message } from "../types";

import { API_URL } from "../services/api";


export default function ChatMessage({
    message
}: {
    message: Message;
}) {

    const isUser = message.role === "user";

    return (

        <article
            className={`message ${
                isUser ? "user-message" : "assistant-message"
            }`}
        >

            <div className="avatar">

                {isUser
                    ? <User size={19} />
                    : <Bot size={19} />
                }

            </div>

            <div className="message-content">

                <div className="message-author">
                    {isUser ? "You" : "RAG Assistant"}
                </div>

                {isUser ? (

                    <p className="user-text">
                        {message.content}
                    </p>

                ) : (

                    <div className="markdown">

                        <ReactMarkdown
                            remarkPlugins={[remarkGfm]}
                            skipHtml
                            components={{
                                img: () => null,
                                a: ({ children }) => (
                                    <span>{children}</span>
                                )
                            }}
                        >
                            {message.content}
                        </ReactMarkdown>

                    </div>

                )}

                {!!message.citations?.length && (

                    <div className="citations">

                        <h4>Supporting sources</h4>

                        {message.citations.map((citation) => (

                            <details
                                key={citation.id}
                                className="citation-card"
                                open={citation.modality === "image"}
                            >

                                <summary>

                                    {citation.modality === "image"
                                        ? <ImageIcon size={16} />
                                        : <FileText size={16} />
                                    }

                                    <strong>[{citation.id}]</strong>

                                    <span>
                                        {citation.source || "Unknown"}
                                    </span>

                                    <small>
                                        {citation.page !== null
                                            ? `Page ${citation.page}`
                                            : "Page unavailable"}
                                    </small>

                                </summary>

                                {citation.modality === "image"
                                    && citation.image_url
                                    ? (

                                        <img
                                            className="citation-image"
                                            src={`${API_URL}${citation.image_url}`}
                                            alt={`Visual evidence ${citation.id}`}
                                            loading="lazy"
                                        />

                                    ) : (

                                        <p className="citation-text">
                                            {citation.content}
                                        </p>

                                    )
                                }

                            </details>

                        ))}

                    </div>
                )}

                {message.duration !== undefined && (

                    <div className="response-time">
                        <Clock size={13} />
                        {message.duration.toFixed(2)} seconds
                    </div>

                )}

            </div>

        </article>
    );
}