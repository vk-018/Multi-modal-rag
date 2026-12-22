from src.core.config import config
from src.ingestion.pdf_loader import load_pdf


# Construct the sample PDF path.
file_path = config.DATA_DIR / "raw" / "Internship_Report_With_Certificate.pdf"

# Load page-level documents.
documents = load_pdf(file_path)

print(f"\nTotal extracted documents: {len(documents)}")

# Display a preview of the first two pages.
for document in documents[:2]:

    print("\n" + "=" * 50)

    # Display source information.
    print("Metadata:", document.metadata)

    # Display the first 500 characters.
    print("Content:", document.page_content[:500])