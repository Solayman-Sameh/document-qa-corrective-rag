"""Local Gradio interface with a visible corrective retrieval trace."""
import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr

from .config import ALL_COURSES, COURSES, LLM_MODEL, UPLOAD_COURSE
from .corrective import CorrectiveRAG
from .rag_chain import RAGChain
from .uploads import build_uploaded_store
from .vector_store import VectorStore, corpus_fingerprint


CSS = '''
.gradio-container {width:100%!important;max-width:1050px!important;box-sizing:border-box!important;margin:auto!important;padding:16px 24px!important;font-family:'Google Sans','Segoe UI',Arial,sans-serif!important;background:white!important;}
footer {display:none!important;}
.brandline {display:flex;align-items:center;gap:12px;border-bottom:1px solid #e2e5e4;padding-bottom:20px;}
.brandmark {width:42px;height:42px;border-radius:12px;background:#24765f;color:white;display:grid;place-items:center;font-size:22px;font-weight:750;}
.brandname {font-size:22px;font-weight:720;letter-spacing:-.7px;}
.muted {color:#64716e;font-size:12px;}
.welcome {text-align:center;padding:12px 0;}
.welcome b {font-size:25px;letter-spacing:-.6px;}
#toolbar {align-items:center!important;gap:12px!important;}
#toolbar button {white-space:nowrap!important;}
#toolbar > .form:has(#scope) {overflow:visible!important;}
#scope {box-sizing:border-box!important;min-width:0!important;width:100%!important;overflow:visible!important;}
#scope input {box-sizing:border-box!important;min-width:0!important;max-width:100%!important;text-overflow:ellipsis!important;caret-color:transparent!important;}
#scope .wrap-inner,#scope input,#scope .icon-wrap {cursor:pointer!important;}
#composer {align-items:end!important;gap:8px!important;}
#composer button {min-height:44px;}
#chat {background:white!important;}
#chat .message {line-height:1.55;}
#chat .message p:last-child > em:only-child {font-size:0.85em!important;color:#64716e!important;}
@media(max-width:740px) {.gradio-container {padding:12px!important;} #scope {min-width:0!important;}}
'''


def theme():
    return gr.themes.Base(font=['Google Sans','Segoe UI','Arial','sans-serif']).set(
        body_background_fill='#ffffff',body_text_color='#202927',
        background_fill_primary='#ffffff',background_fill_secondary='#f4f5f5',
        border_color_primary='#e2e5e4',block_background_fill='#ffffff',
        block_border_color='#e2e5e4',input_background_fill='#f4f5f5',
        button_primary_background_fill='#24765f',button_primary_background_fill_hover='#20654f',
        button_primary_text_color='#ffffff',button_secondary_background_fill='#f4f5f5',
        button_secondary_text_color='#202927',block_shadow='none',body_text_size='14px')


def sample_store():
    return VectorStore.load(fingerprint=corpus_fingerprint())


def build_app(default_store=None):
    def load_samples():
        try:
            store = default_store if default_store is not None else sample_store()
            return store, gr.update(choices=[ALL_COURSES, *COURSES.values()], value=ALL_COURSES), (
                "**Ready:** Sample courses are available. Choose a course and ask a question."), [], {}, "", ""
        except Exception:
            return None, gr.update(choices=[ALL_COURSES], value=ALL_COURSES), (
                "**Sample courses unavailable.** Try uploading documents, or ask the app administrator to prepare the sample courses."), [], {}, "", ""

    def upload(files, previous, selected):
        try:
            store = build_uploaded_store(files)
            return store, gr.update(choices=[UPLOAD_COURSE], value=UPLOAD_COURSE), (
                f"**Ready:** Your documents are prepared. Ask a question about them."), [], {}, "", ""
        except Exception as exc:
            return previous, gr.update(), f"**Could not prepare documents:** {exc}", gr.update(), gr.update(), gr.update(), gr.update()

    def ask(question, course, mode, store, history):
        history = list(history or [])
        if not question.strip():
            return history, "", gr.update(), gr.update(), gr.update()
        trace = {}
        evidence = ""
        summary = ""
        try:
            if store is None:
                store = default_store if default_store is not None else sample_store()
            engine = CorrectiveRAG(store) if mode == "Corrective RAG" else RAGChain(store)
            result = engine.answer(question, course)
            answer = result.text
            if result.sources:
                answer += "\n\n*Sources: " + " · ".join(
                    f"[{s['id']}] {s['source']} ({s['location']}; {s['course']})" for s in result.sources) + "*"
            if mode == "Corrective RAG":
                trace = {"attempts": result.trace, "outcome": "answered" if result.sources else "abstained"}
                attempts = len(result.trace)
                detail = ("Found supporting material and produced a cited answer." if result.sources else
                          "Found potentially relevant material, but could not produce a validated cited answer." if any(t['decision'] == 'sufficient' for t in result.trace) else
                          "Could not find enough supporting material to answer confidently.")
                summary = f"Search attempts: {attempts}. {detail}"
            else:
                trace = {"mode": "standard", "retrieved": len(result.retrieved), "corrections": 0}
                summary = "Searched the documents once using standard search."
            evidence = "\n\n".join(f"[{i}] {c.metadata['source']} — {c.metadata['location']}\n"
                                     f"Similarity: {score:.3f}\n{c.page_content}"
                                     for i, (c, score) in enumerate(result.retrieved, 1))
        except Exception:
            answer = "I couldn't search the documents right now. Try loading sample courses or preparing your documents again."
        history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
        return history, "", trace, evidence, summary

    with gr.Blocks(title="CourseAtlas | Corrective RAG", analytics_enabled=False) as demo:
        state = gr.State(None)
        gr.HTML('<div class="brandline"><span class="brandmark">A</span><div><div class="brandname">CourseAtlas</div><div class="muted">Source-grounded document assistant</div></div></div>')
        gr.HTML('<div class="welcome"><b>Find answers in your documents.</b><div class="muted">Ask a question, get a sourced answer, and explore the evidence.</div></div>')
        with gr.Row(elem_id='toolbar'):
            course = gr.Dropdown([ALL_COURSES, *COURSES.values()], value=ALL_COURSES, label='Search scope', filterable=False, elem_id='scope', min_width=250)
            clear = gr.Button('New conversation', min_width=160)
        status = gr.Markdown('Preparing sample courses…')
        chat = gr.Chatbot(show_label=False, height=280, elem_id='chat', placeholder='Choose a course or add your own documents, then ask a question.', buttons=['copy'])
        with gr.Row(elem_id='composer'):
            question = gr.Textbox(show_label=False, placeholder='Ask a question about your documents.', lines=1, max_lines=4, scale=7, container=False)
            submit = gr.Button('Ask', variant='primary', scale=1, min_width=75)
        with gr.Accordion('Use your own documents', open=False):
            gr.Markdown('Add PDF, CSV, DOCX or TXT files (up to 20 files, 20 MB combined). Your documents replace the sample courses for this session; upload them again in a new session.')
            files = gr.File(label='Documents', file_count='multiple', file_types=['.pdf','.csv','.docx','.txt'], type='filepath')
            with gr.Row():
                index = gr.Button('Prepare documents', variant='primary')
                samples = gr.Button('Switch to sample courses')
        with gr.Accordion('Try an example', open=False):
            gr.Examples(['What is OLAP used for?', 'How do ROS 2 nodes exchange messages?', 'What is overfitting?'], inputs=question)
        with gr.Accordion('How the latest answer was found', open=False):
            summary = gr.Markdown('')
            with gr.Accordion('Source excerpts', open=False):
                evidence = gr.Textbox(label='Evidence', lines=10, interactive=False, placeholder='No supporting excerpts retrieved for the last question.')
            with gr.Accordion('Technical search details', open=False):
                trace = gr.JSON(label='Search attempts and evidence grades')
        with gr.Accordion('Advanced settings', open=False):
            mode = gr.Radio([('Thorough search (recommended)', 'Corrective RAG'), ('Standard search', 'Standard RAG')], value='Corrective RAG', label='Search mode', info='Thorough search checks the evidence and retries weak searches. Standard search searches once.')
            gr.Markdown(f'Local model: `{LLM_MODEL}`. Evidence checks are not a guarantee of accuracy.')
        setup_outputs = [state, course, status, chat, trace, evidence, summary]
        demo.load(load_samples, outputs=setup_outputs)
        samples.click(load_samples, outputs=setup_outputs)
        index.click(upload, [files, state, course], setup_outputs)
        inputs = [question, course, mode, state, chat]
        outputs = [chat, question, trace, evidence, summary]
        submit.click(ask, inputs, outputs)
        question.submit(ask, inputs, outputs)
        clear.click(lambda: ([], "", {}, "", ""), outputs=outputs)
    return demo


if __name__ == "__main__":
    build_app().queue().launch(server_name="127.0.0.1", share=False, inbrowser=False,
                               theme=theme(), css=CSS, footer_links=[],
                               head='<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Google+Sans:wght@400;500;600;700&amp;display=swap">')
