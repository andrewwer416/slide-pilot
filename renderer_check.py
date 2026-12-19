"""
title: Slide Pilot Renderer Check
description: Administrator-only local PDFium test with a blank page.
version: 1.0.0
"""

import asyncio
import threading


def local_renderer_check():
    try:
        import pypdfium2 as pdfium

        with (
            vars(pdfium).setdefault("_slide_pilot_render_lock", threading.Lock()),
            pdfium.PdfDocument.new() as doc,
        ):
            page = doc.new_page(96, 48)
            bitmap = page.render()
            try:
                with bitmap.to_pil() as image:
                    if image.size != (96, 48):
                        raise ValueError
            finally:
                bitmap.close()
                page.close()
        return "Local PDF renderer OK. No separate renderer needed."
    except Exception:
        return "Local PDF renderer unavailable. Configure the separate renderer in the Function Valves."


class Pipe:
    async def pipe(self, body: dict, __user__: dict = None, __task__=None):
        if not __user__ or __user__.get("role") != "admin":
            return "Access denied."
        if __task__:
            return ""
        return await asyncio.to_thread(local_renderer_check)
