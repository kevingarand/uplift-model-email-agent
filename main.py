from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
import os
import base64
from typing import List, Tuple
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from tqdm import tqdm 
from tools import uplift_tool

# Gmail API scope
SCOPES = ["https://www.googleapis.com/auth/gmail.compose"]

load_dotenv()

# Gmail Auth Helper
def gmail_service():
    creds = None
    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file("token.json", SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file("credentials_uplift_emailer.json", SCOPES)
            creds = flow.run_local_server(port=0)
        with open("token.json", "w") as token:
            token.write(creds.to_json())
    return build("gmail", "v1", credentials=creds)


# Create Gmail Draft (HTML)
def create_draft(service, to: str, subject: str, html_body: str):
    message = f"To: {to}\r\nSubject: {subject}\r\nContent-Type: text/html; charset=UTF-8\r\n\r\n{html_body}"
    encoded_message = base64.urlsafe_b64encode(message.encode("utf-8")).decode("utf-8")
    create_message = {"message": {"raw": encoded_message}}
    draft = service.users().drafts().create(userId="me", body=create_message).execute()
    print(f"Draft created for {to}: {draft['id']}")

# Generate uniform HTML email body with Gemini (per discount level)
def make_email_template(llm, company: str, action: str, reason: str, offer: str) -> str:
    prompt = ChatPromptTemplate.from_template(
        """Write a professional but warm HTML promotional email.
        Use the placeholder {{name}} where the customer's first name should go.
        The company sending this is: {company}.
        The discount to mention is: {offer}.
        The reason for this promotion is: {reason}.
        Include a bold headline, paragraph text, and a prominent CTA button mentioning the offer.
        Output raw HTML only - no Markdown or triple backticks."""
    )

    chain = prompt | llm
    response = chain.invoke(
        {
            "company": company,
            "offer": offer,
            "reason": reason,
        }
    )
    html = response.content

    # Ensuring ```html doesn't appear at the start of the email
    html = html.strip()
    if html.startswith("```"):
        html = html.split("```", 2)[1]
        if html.lower().startswith("html"):
            html = html[4:].lstrip() 
    if html.endswith("```"):
        html = html[: -3].strip()

    return html

# Main Runner
def run_campaign(file_path: str, company: str, reason: str, high: str, medium: str, low: str):
    uplifted_df = uplift_tool(file_path)

    # Count how many emails need to be generated
    num_emails = uplifted_df["Discount Action"].isin(["High", "Medium", "Low"]).sum()
    print(f"Total emails to generate: {num_emails}")

    # Setup Gemini LLM
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

    # Pre-generate one template per discount type
    templates = {
        "High": make_email_template(llm, company, "High", reason, high),
        "Medium": make_email_template(llm, company, "Medium", reason, medium),
        "Low": make_email_template(llm, company, "Low", reason, low),
    }

    drafts: List[Tuple[str, str, str]] = []
    for _, row in uplifted_df.iterrows():
        action = row["Discount Action"]
        if action not in templates:
            continue

        to = row["email"]
        name = row["name"]
        subject = f"Special {reason} Offer from {company}"

        # Personalize the pre-generated template
        html_body = templates[action].replace("{name}", name)

        if html_body.strip():
            drafts.append((to, subject, html_body))

    # Gmail service
    service = gmail_service()
    from tqdm import tqdm
    for to, subject, html_body in tqdm(drafts, desc="Creating drafts"):
        create_draft(service, to, subject, html_body)


# User inputs
if __name__ == "__main__":
    company = input("Enter your company name: ").strip()
    reason = input("Enter the reason for discount (e.g. Back to School, Flash Sale, Thank You): ").strip()
    high = input("Enter the High discount (e.g. 50% off your next order): ").strip()
    medium = input("Enter the Medium discount (e.g. 30% off this week): ").strip()
    low = input("Enter the Low discount (e.g. 10% off just for you): ").strip()
    file_path = input("Enter the name of your file, including the type (e.g. customer.csv): ").strip()

    run_campaign(
        file_path=file_path,
        company=company,
        reason=reason,
        high=high,
        medium=medium,
        low=low,
    )
