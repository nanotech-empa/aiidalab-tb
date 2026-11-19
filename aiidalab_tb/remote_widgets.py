"""One review/submit/reopen path for native PythTB Codes, local or remote."""

from html import escape

import ipywidgets as ipw

from . import remote_services as services


class RemotePanel(ipw.VBox):
    def __init__(self, get_request, on_result):
        self.get_request, self.on_result = get_request, on_result
        self._reviewed = None
        self._request_factory = get_request
        self._purpose = "Model and bands"
        self.opened_uuid = None
        self.code = ipw.Dropdown(description="Code", options=[("Refresh codes", None)])
        self.threads = ipw.IntText(value=4, description="CPU threads")
        self.memory = ipw.IntText(value=4096, description="Memory MiB")
        self.walltime = ipw.IntText(value=1200, description="Walltime s")
        self.recompute = ipw.Checkbox(value=False, description="Recompute identical request")
        self.refresh = ipw.Button(description="Refresh codes")
        self.review = ipw.Button(description="Review calculation")
        self.submit = ipw.Button(description="Submit once", disabled=True, button_style="success")
        self.uuid = ipw.Text(description="Result UUID", layout=ipw.Layout(width="100%"))
        self.open_button = ipw.Button(description="Open / refresh result")
        self.status = ipw.HTML()
        self.details = ipw.VBox([
            self.code,
            ipw.HBox([self.threads, self.memory, self.walltime], layout=ipw.Layout(flex_flow="row wrap")),
            self.recompute,
            ipw.HBox([self.refresh, self.review, self.submit], layout=ipw.Layout(flex_flow="row wrap")),
            self.uuid, self.open_button, self.status,
        ], layout=ipw.Layout(width="100%"))
        super().__init__([ipw.HTML("<b>Execution</b><br><small>Select a PythTB Code on localhost or a remote computer. Calculations run through AiiDA; plots use saved results.</small>"), self.details])
        for control in (self.code, self.threads, self.memory, self.walltime, self.recompute):
            control.observe(self.invalidate, names="value")
        self.refresh.on_click(self._refresh)
        self.review.on_click(self._review)
        self.submit.on_click(self._submit)
        self.open_button.on_click(self._open)

    def invalidate(self, *_):
        self._reviewed = None
        self.submit.disabled = True

    def _error(self, error):
        self.status.value = f"<span style='color:#b22222'>{escape(str(error))}</span>"

    def _refresh(self, *_):
        try:
            self.code.options = [("Select configured PythTB worker", None), *services.available_codes()]
            self.status.value = "Only enabled, source-matching PythTB Codes are listed."
        except Exception as error:
            self._error(error)

    def _selection(self):
        if not self.code.value:
            raise ValueError("Select a configured PythTB worker.")
        request = self._request_factory()
        services.check_request_code(self.code.value, request)
        options = services.resource_options(self.threads.value, self.memory.value, self.walltime.value)
        return services.submission_identity(self.code.value, request, options), request

    def _review(self, *_):
        self.review_from(self.get_request, "Model and bands")

    def review_from(self, factory, purpose):
        self._request_factory = factory
        self._purpose = purpose
        self.invalidate()
        try:
            digest, request = self._selection()
            self._reviewed = (digest, request)
            self.submit.disabled = False
            self.status.value = (f"{escape(purpose)} on {escape(self.code.label)}: 1 process × {self.threads.value} CPU threads, "
                f"{self.memory.value} MiB, {self.walltime.value} s. "
                + ("Uses the saved model and mean-field densities; no SCF is repeated. "
                   if request.get("operation") in ("orbital", "wannier") else
                   "Geometry, hoppings, Hubbard settings and band path frozen. ") +
                "An identical existing request is reopened unless Recompute is selected.")
        except Exception as error:
            self._error(error)

    def _submit(self, *_):
        if self.submit.disabled:
            return
        self.submit.disabled = True
        try:
            digest, request = self._selection()
            if not self._reviewed or digest != self._reviewed[0]:
                raise ValueError("Inputs or resources changed; review again.")
            uuid, reused = services.submit_request(self.code.value, request, self.threads.value,
                self.memory.value, self.walltime.value, self.recompute.value)
            self.uuid.value = uuid
            self.status.value = f"{'Reopened existing request' if reused else 'Submitted once'}: {escape(uuid)}. Open / refresh to inspect it."
        except Exception as error:
            self._error(error)
        finally:
            self.invalidate()

    def _open(self, *_):
        try:
            request, result = services.read_result(self.uuid.value.strip())
            self.opened_uuid = self.uuid.value.strip()
            self.on_result(request, result)
            summary = result[0]
            self.status.value = (f"Opened {escape(self.uuid.value)}; {escape(summary['status'])}. "
                                 "Plot controls use the stored bands; no new job was submitted.")
        except Exception as error:
            self._error(error)
