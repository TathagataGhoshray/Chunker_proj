import os
import time
from reranker import CrossEncoderReranker

from config import (
    PDF_DIR,
    AUDIO_DIR,
    INITIAL_SEARCH_K,
    RERANK_TOP_K ,
    RETRY_SEARCH_K ,
    RETRY_RERANK_K,
    VIDEO_DIR
)
from parser import PDFParser
from chunker import DocumentChunker
from embedder import DocumentEmbedder
from search import SemanticSearcher
from llm import LocalLLM
from judge import RetrievalJudge
from audio_parser import AudioParser
from video_parser import VideoParser
from video_frame_parser import VideoFrameParser
from video_frame_processor import VideoFrameProcessor

def main():
    index_start = time.perf_counter()
    print("=" * 80)
    print("Multimodal Conversational CRAG")
    print("=" * 80)

    print("\nSupported Formats")
    print("-----------------------------")
    print("PDF   : .pdf")
    print("Audio : .mp3 .wav .m4a .flac")
    print("Video : .mp4 .avi .mov .mkv")

    source_name = input("\nEnter file name : ").strip()

    extension = os.path.splitext(source_name)[1].lower()

    if extension == ".pdf":

        source_path = os.path.join(
            PDF_DIR,
            source_name
        )

        print(f"\nSelected PDF : {source_name}")

        if not os.path.exists(source_path):
            print(f"\nFile not found: {source_path}")
            return

        parser = PDFParser()

        try:
            parser.parse_pdf(source_path)

        except Exception as e:
            print(f"\nPDF Parsing Failed : {e}")
            return


    elif extension in [
        ".mp3",
        ".wav",
        ".m4a",
        ".flac"
    ]:
        source_path = os.path.join(
            AUDIO_DIR,
            source_name
        )

        print(f"\nSelected Audio : {source_name}")

        if not os.path.exists(source_path):
            print(f"\nFile not found: {source_path}")
            return

        parser = AudioParser()

        try:
            parser.parse_audio(source_path)
        except Exception as e:
            print(f"\nAudio Parsing Failed : {e}")
            return
    elif extension in [
        ".mp4",
        ".avi",
        ".mov",
        ".mkv"
    ]:
        source_path = os.path.join(
            VIDEO_DIR,
            source_name
        )

        print(
            f"\nSelected Video : {source_name}"
        )

        if not os.path.exists(
                source_path
        ):
            print(
                f"\nFile not found: "
                f"{source_path}"
            )

            return

        # -------------------------------------------------
        # Video Transcript
        # -------------------------------------------------

        parser = VideoParser()

        try:

            parser.parse_video(
                source_path
            )

        except Exception as e:

            print(
                f"\nVideo Parsing Failed : "
                f"{e}"
            )

            return

        # -------------------------------------------------
        # Video Frame Extraction
        # -------------------------------------------------

        print("\n")
        print("=" * 80)
        print("VIDEO FRAME PROCESSING")
        print("=" * 80)

        frame_parser = VideoFrameParser()

        try:

            frames = (
                frame_parser.parse_video_frames(
                    source_path
                )
            )

        except Exception as e:

            print(
                f"\nVideo Frame Extraction Failed : "
                f"{e}"
            )

            return

        if not frames:
            print(
                "\nNo video frames were extracted."
            )

            return

        print(
            f"\nExtracted Frames : "
            f"{len(frames)}"
        )

        # -------------------------------------------------
        # Vision Processing
        # -------------------------------------------------

        frame_processor = (
            VideoFrameProcessor()
        )

        try:

            processed_frames = (
                frame_processor.process_frames(
                    frames
                )
            )

        except Exception as e:

            print(
                f"\nVideo Frame Processing Failed : "
                f"{e}"
            )

            return

        if not processed_frames:
            print(
                "\nNo video frames were processed."
            )

            return

        print(
            f"\nProcessed Frames : "
            f"{len(processed_frames)}"
        )

        # -------------------------------------------------
        # Save Visual Results
        # -------------------------------------------------

        try:

            frame_processor.save_results(
                processed_frames
            )

        except Exception as e:

            print(
                f"\nSaving Video Frame Results Failed : "
                f"{e}"
            )

            return

        print(
            "\nVideo transcript and visual "
            "frame processing completed."
        )


    else:
        print(f"\nUnsupported file type : {extension}")
        return

    print(f"\nParser : {parser.__class__.__name__}")
    print("\nInput Processing Completed Successfully.")

    # -----------------------------------------------------
    # STEP 2
    # Chunk & Embed
    # -----------------------------------------------------

    try:
        chunker = DocumentChunker()
        chunker.chunk_document(
            source_name=source_name
        )
        print("\nChunking completed.")
        embedder = DocumentEmbedder()
        embedder.create_embeddings()
        print("\nEmbeddings created successfully.")
        index_end = time.perf_counter()
        print(f"Indexing Time : {(index_end - index_start):.3f} sec")

    except Exception as e:
        print(f"\nIndexing Failed : {e}")
        return

    print("\n")
    print("=" * 80)
    print("INITIALIZING AI COMPONENTS")
    print("=" * 80)

    searcher = SemanticSearcher()
    reranker = CrossEncoderReranker()
    judge = RetrievalJudge()

    llm = LocalLLM()
    print("\nAI Components Initialized Successfully.")

    print("\n")
    print("=" * 80)
    print("INDEXING SUMMARY")
    print("=" * 80)

    print(f"Document   : {source_name}")
    print(f"Parser     : {parser.__class__.__name__}")
    print("Indexer    : ChromaDB")
    print("Retriever  : BGE Embeddings + ChromaDB + CrossEncoder")
    print(f"Generator  : {llm.model}")
    print(f"Judge      : {llm.model}")
    print("=" * 80)
    print("\n")
    print("=" * 80)
    print("Interactive Document Chat")
    print("=" * 80)

    print("Type your question.")
    print("Type 'exit' to quit.\n")

    print("\n")
    print("=" * 80)
    print(f"Indexed Document : {source_name}")
    print("=" * 80)

    while True:

        question = input("Ask a question > ").strip()

        if not question:
            print("Please enter a question.\n")
            continue

        if question.lower() in ["exit", "quit", "q"]:
            print("\nThank you for using Multimodal Conversational CRAG.")
            break

        total_start = time.perf_counter()

        search_query = llm.rewrite_question(question)
        print(f"\nSearch Query : {search_query}")

        # -----------------------------------------
        # Step 1 : Initial Retrieval
        # -----------------------------------------

        print("\nSearch Strategy")
        print("-" * 40)
        print(f"Semantic Search : Top-{INITIAL_SEARCH_K}")
        print(f"Re-ranker       : Top-{RERANK_TOP_K}")
        results = searcher.search(
            search_query,
            top_k=INITIAL_SEARCH_K,
            source=source_name
        )

        results = reranker.rerank(
            question,
            results,
            top_k=RERANK_TOP_K
        )
        searcher.display_results(results)

        context = searcher.build_context(results)

        if not context:
            print("\nNo relevant context found.\n")
            continue

        # -----------------------------------------
        # Step 2 : Judge Retrieval Quality
        # -----------------------------------------

        judge_score, decision = judge.evaluate(
            question,
            context
        )

        print(
            f"\nRetrieval Quality : "
            f"{judge_score}% ({decision})"
        )
        if decision == "GOOD":
            print("Retrieval accepted by CRAG Judge.")
        else:
            print("Retrieval rejected by CRAG Judge.")

        print(
            f"Context Size : {len(context)} characters"
        )

        print(f"\nRetrieval Quality : {decision}")

        # -----------------------------------------
        # Step 3 : Retry if Retrieval is Poor
        # -----------------------------------------

        if decision == "BAD":

            print(
                f"\nRetrying with broader retrieval "
                f"(Top-{RETRY_SEARCH_K})...\n"
            )

            results = searcher.search(
                search_query,
                top_k=RETRY_SEARCH_K,
                source=source_name
            )

            print("\nRetry Strategy")
            print("-" * 40)
            print(f"Semantic Search : Top-{RETRY_SEARCH_K}")
            print(f"Re-ranker       : Top-{RETRY_RERANK_K}")
            results = reranker.rerank(
                question,
                results,
                top_k=RETRY_RERANK_K
            )

            searcher.display_results(results)

            context = searcher.build_context(results)

            if context:
                print(
                    f"Updated Context Size : {len(context)} characters"
                )
                judge_score, decision = judge.evaluate(
                    question,
                    context
                )

                print(
                    f"\nSecond Evaluation : "
                    f"{judge_score}% ({decision})"
                )

                print(f"\nSecond Evaluation : {decision}")

        # -----------------------------------------
        # Step 4 : Final Decision
        # -----------------------------------------

        if decision == "GOOD":

            answer = llm.generate_response(
                question,
                context
            )

        else:

            answer = (
                "Sorry, I couldn't find enough relevant "
                "information in the indexed documents."
            )

        total_end = time.perf_counter()

        print("\n")
        print("=" * 80)
        print("ANSWER")
        print("=" * 80)

        print(answer)

        print("\n")
        print("=" * 80)
        print(f"Total Time : {(total_end-total_start):.3f} sec")
        print("=" * 80)
        print()


if __name__ == "__main__":
    main()