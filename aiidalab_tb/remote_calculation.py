"""A native CalcJob for the app-owned PythTB worker, without PythonJob."""

import json

from aiida import orm
from aiida.common import CalcInfo, CodeInfo
from aiida.engine import CalcJob
from aiida.parsers import Parser

from .remote_worker import PROTOCOL, engine_identity, request_identity


class PythtbCalculation(CalcJob):
    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input("request", valid_type=orm.Dict)
        spec.input("source_structure", valid_type=orm.StructureData, required=False)
        spec.input("reference_result", valid_type=orm.FolderData, required=False)
        spec.input("reference_request", valid_type=orm.Dict, required=False)
        spec.input("metadata.options.parser_name", default="empa_tb.calculate")
        spec.input("metadata.options.input_filename", default="input.json")
        spec.input("metadata.options.output_filename", default="worker.out")
        spec.output("summary", valid_type=orm.Dict)
        spec.exit_code(300, "ERROR_RESULT_MISSING", message="The PythTB worker did not produce a result.")
        spec.exit_code(301, "ERROR_RESULT_IDENTITY", message="The result does not match the reviewed model inputs/source.")
        spec.exit_code(302, "ERROR_NOT_CONVERGED", message="The requested mean-field or Wannier localization did not converge; inspect the stored diagnostics.")

    def prepare_for_submission(self, folder):
        request = self.inputs.request.get_dict()
        if request.get("protocol") != PROTOCOL or request.get("engine_sha256") != engine_identity():
            raise ValueError("App/worker model source must match before submission.")
        operation = request.get("operation", "solve")
        if operation not in ("solve", "orbital", "wannier"):
            raise ValueError("Choose a model calculation or a stored-model orbital.")
        if operation in ("orbital", "wannier"):
            if "reference_result" not in self.inputs or "reference_request" not in self.inputs:
                raise ValueError("Orbital evaluation requires the saved model result and request.")
            if self.inputs.reference_request.get_dict() != request["base_request"]:
                raise ValueError("The orbital source differs from the saved model request.")
        with folder.open("input.json", "w") as stream:
            json.dump(request, stream, allow_nan=False)
        code = CodeInfo()
        code.code_uuid = self.inputs.code.uuid
        code.cmdline_params = ["input.json", "result.npz"]
        if operation in ("orbital", "wannier"):
            code.cmdline_params += ["--reference", "reference.npz"]
        code.stdout_name = "worker.out"
        code.withmpi = False
        info = CalcInfo()
        info.codes_info = [code]
        if operation in ("orbital", "wannier"):
            info.local_copy_list = [(self.inputs.reference_result.uuid, "result.npz", "reference.npz")]
        info.retrieve_list = ["result.npz", "worker.out"]
        if operation == "wannier":
            info.retrieve_list.append("wannier-model.zip")
        return info


class PythtbParser(Parser):
    def parse(self, **kwargs):
        import numpy as np
        try:
            with self.retrieved.base.repository.open("result.npz", "rb") as stream:
                with np.load(stream, allow_pickle=False) as result:
                    summary = json.loads(str(result["summary"]))
        except (OSError, ValueError, KeyError):
            return self.exit_codes.ERROR_RESULT_MISSING
        request = self.node.inputs.request.get_dict()
        if (summary.get("protocol") != PROTOCOL
                or summary.get("request_sha256") != request_identity(request)
                or summary.get("engine_sha256") != request.get("engine_sha256")):
            return self.exit_codes.ERROR_RESULT_IDENTITY
        if request.get("operation") == "wannier" and summary.get("postprocess_engine_sha256") != request.get("postprocess_engine_sha256"):
            return self.exit_codes.ERROR_RESULT_IDENTITY
        self.out("summary", orm.Dict(dict=summary))
        if summary["status"] != "completed":
            return self.exit_codes.ERROR_NOT_CONVERGED
