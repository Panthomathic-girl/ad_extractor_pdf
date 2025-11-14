# src/module.py
import logging
from pathlib import Path
from typing import Union
import tempfile
import httpx
import google.generativeai as genai
from .config import Config
from .utils import save_raw_response

# ----------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# Gemini configuration
# ----------------------------------------------------------------------
def configure_gemini():
    """Configure Gemini API using Config."""
    try:
        Config.validate()
        genai.configure(api_key=Config.GEMINI_API_KEY)
        logger.info("Gemini API configured successfully")
    except Exception as e:
        logger.error(f"Failed to configure Gemini API: {str(e)}")
        raise


# ----------------------------------------------------------------------
# Main public function
# ----------------------------------------------------------------------
def document_parsing(
    pdf_file_path: Union[str, Path],
    model_name: str = "gemini-2.5-flash",
    use_file_api: bool = True,
    temperature: float = 0.3,
    max_output_tokens: int = 8192
) -> str:
    """
    Parse advertisements from a PDF (local or URL) using Google Gemini.
    Returns **raw LLM text response** (JSON string).

    Args:
        pdf_file_path: Local file path **or** public URL.
        model_name: Gemini model (default gemini-1.5-flash).
        use_file_api: Force File-API upload (recommended).
        temperature: Sampling temperature.
        max_output_tokens: Max tokens in response.

    Returns:
        str: Raw Gemini response.
    """
    try:
        configure_gemini()
        model = genai.GenerativeModel(model_name)

        prompt = (
            "Extract advertisement details from this PDF. For each ad, provide:\n"
            "- brand_name (or 'Unknown')\n"
            "- description (up to 200 characters)\n"
            "- dimensions (e.g., 'Full page', 'Half page', 'Quarter page', 'Medium block', 'Small block')\n"
            "- position (e.g., 'Top left', 'Middle center', 'Bottom right')\n"
            "- page_no\n"
            "- ad_type (classified / display / public_notice / tender / recruitment)\n"
            "- color_mode (black-white / coloured)\n\n"
            "Output ONLY valid JSON with keys: 'newspaper_edition', 'newspaper_date', 'ads'.\n"
            "Do NOT wrap in ```json```\n"
        )

        # --------------------------------------------------------------
        # 1. Load PDF bytes
        # --------------------------------------------------------------
        pdf_input = str(pdf_file_path)
        if Path(pdf_input).exists():
            with open(pdf_input, "rb") as f:
                pdf_bytes = f.read()
            logger.info(f"Loaded local PDF: {pdf_input}")
        else:
            logger.info(f"Fetching PDF from URL: {pdf_input}")
            resp = httpx.get(pdf_input)
            resp.raise_for_status()
            pdf_bytes = resp.content

        size_mb = len(pdf_bytes) / (1024 * 1024)
        logger.info(f"PDF size: {size_mb:.2f} MB")

        # --------------------------------------------------------------
        # 2. Generation config
        # --------------------------------------------------------------
        generation_config = genai.types.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            top_p=0.8,
            top_k=40
        )

        # --------------------------------------------------------------
        # 3. Call Gemini (File API or inline)
        # --------------------------------------------------------------
        response_text = ""

        if size_mb > 20 or use_file_api:
            logger.info("Using Gemini File API")
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
            tmp.write(pdf_bytes)
            tmp_path = tmp.name
            tmp.close()

            try:
                uploaded = genai.upload_file(path=tmp_path, mime_type="application/pdf")
                logger.info(f"Uploaded file: {uploaded.name}")

                resp = model.generate_content(
                    [uploaded, prompt],
                    generation_config=generation_config
                )
                response_text = resp.text.strip() if resp and resp.text else ""
            finally:
                Path(tmp_path).unlink(missing_ok=True)
        else:
            logger.info("Processing inline (small PDF)")
            content = [{"mime_type": "application/pdf", "data": pdf_bytes}, prompt]
            resp = model.generate_content(content, generation_config=generation_config)
            response_text = resp.text.strip() if resp and resp.text else ""

        if not response_text:
            response_text = "No response generated."
            logger.warning(response_text)
        else:
            logger.info("Document parsing completed")

        # --------------------------------------------------------------
        # 4. Save raw response (debug)
        # --------------------------------------------------------------
        save_raw_response(response_text, pdf_file_path)

        return response_text

    except Exception as e:
        err = f"Document parsing failed: {str(e)}"
        logger.error(err)
        return err


# ----------------------------------------------------------------------
# Demo / direct-run block (exactly what you asked for)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # ----> CHANGE THIS PATH TO YOUR PDF <----
    pdf_file = "ad_details_pdf.pdf"                     # <-- put your PDF here
    # ---------------------------------------

    response = document_parsing(pdf_file)
    print("\n=== RAW GEMINI RESPONSE ===\n")
    print(response)