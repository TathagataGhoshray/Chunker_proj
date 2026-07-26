import json
import os
from pathlib import Path

from docling.document_converter import DocumentConverter

from config import EXTRACTED_DIR


class PDFParser:

    def __init__(self):
        self.converter = DocumentConverter()

    def parse_pdf(self, pdf_path):

        print(f"\nReading PDF : {pdf_path}")

        result = self.converter.convert(pdf_path)

        document = result.document

        # -------------------------------------------------------
        # Save Markdown (Best format for RAG)
        # -------------------------------------------------------

        markdown = document.export_to_markdown()

        md_file = os.path.join(
            EXTRACTED_DIR,
            "document.md"
        )

        with open(md_file, "w", encoding="utf-8") as f:
            f.write(markdown)

        # -------------------------------------------------------
        # Save JSON (For debugging)
        # -------------------------------------------------------

        try:
            data = document.export_to_dict()

            json_file = os.path.join(
                EXTRACTED_DIR,
                "docling_output.json"
            )

            with open(json_file, "w", encoding="utf-8") as f:
                json.dump(
                    data,
                    f,
                    indent=2,
                    ensure_ascii=False
                )

        except Exception as ex:
            print("Could not export JSON:", ex)

        # -------------------------------------------------------
        # Create simple elements from markdown
        # -------------------------------------------------------

        elements = []

        current_page = 1

        paragraphs = markdown.split("\n\n")

        idx = 1

        for para in paragraphs:

            text = para.strip()

            if not text:
                continue

            if text.startswith("#"):
                element_type = "heading"

            elif "<!-- image -->" in text:
                continue

            elif text.startswith("![]"):
                element_type = "image"

            elif "|" in text and "---" in text:
                element_type = "table"

            else:
                element_type = "text"

            elements.append(
                {
                    "id": idx,
                    "page": current_page,
                    "type": element_type,
                    "content": text
                }
            )

            idx += 1

        # -------------------------------------------------------

        extraction_file = os.path.join(
            EXTRACTED_DIR,
            "extracted.json"
        )

        with open(extraction_file, "w", encoding="utf-8") as f:
            json.dump(
                elements,
                f,
                indent=4,
                ensure_ascii=False
            )

        # -------------------------------------------------------
        # Summary
        # -------------------------------------------------------

        print("\n========== DOCUMENT SUMMARY ==========\n")

        summary = {}

        for item in elements:
            summary[item["type"]] = summary.get(item["type"], 0) + 1

        for k, v in summary.items():
            print(f"{k:15} : {v}")

        print("\n======================================")

        print("\n========== PREVIEW ==========\n")

        for item in elements[:10]:

            print(f"Page : {item['page']}")
            print(f"Type : {item['type']}\n")

            preview = item["content"][:250]

            print(preview)

            print("-" * 80)

        print(f"\nSaved Markdown  -> {md_file}")
        print(f"Saved JSON      -> {extraction_file}")

        return elements


if __name__ == "__main__":

    parser = PDFParser()

    pdf = input("PDF Path : ")

    parser.parse_pdf(pdf)