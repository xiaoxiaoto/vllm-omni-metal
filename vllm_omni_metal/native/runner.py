# SPDX-License-Identifier: Apache-2.0
"""Native scheduler-driven Torch runner; model implementations remain upstream."""

import inspect
from dataclasses import dataclass, field
from types import SimpleNamespace

import torch
from vllm.config import set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.model_loader import get_model
from vllm_metal.v1.logits_processors import LogitsProcessors
from vllm_metal.v1.sampling import Sampler, SamplingMetadata
from vllm_omni.core.sched.omni_scheduling_coordinator import uses_native_mrv2_data_plane
from vllm_omni.data_entry_keys import flatten_payload
from vllm_omni.engine.serialization import deserialize_additional_information
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.utils.mm_outputs import build_mm_cpu, partition_payload_list, snapshot_mm_payload
from vllm_omni.worker.omni_connector_model_runner_mixin import OmniConnectorModelRunnerMixin
from vllm_omni.worker.output.payload_build import build_omni_mm_payload
from vllm_omni.worker.sampling_utils import call_model_sampler
from vllm_omni.worker.sparse_audio import resolve_sparse_mm_req_ids
from vllm_omni.worker_v2.omni_ar_model_runner import _ensure_tensor_values
from vllm_omni.worker_v2.omni_data_plane import OmniRunnerDataPlane
from vllm_omni.worker_v2.warmup import is_warmup_request

from vllm_omni_metal.execution.autorelease import autorelease_pool
from vllm_omni_metal.native.attention import MetalAttentionMetadata
from vllm_omni_metal.native.compat import adapt_mps_capture_queries
from vllm_omni_metal.native.spec_decode import (
    NgramDraftProposer,
    verify_draft_tokens_greedy,
    verify_draft_tokens_stochastic,
)
from vllm_omni_metal.platform import MetalOmniPlatform
from vllm_omni_metal.quantization.runtime import configure_model_quantization


@dataclass
class NativeRequestState:
    req_id: str
    prompt_token_ids: list[int]
    sampling_params: object
    block_ids: tuple[list[int], ...]
    num_computed_tokens: int = 0
    output_token_ids: list[int] = field(default_factory=list)
    generator: object = None
    additional_information_cpu: dict = field(default_factory=dict)
    external_req_id: str | None = None
    finished: bool = False

    @property
    def request_id(self):
        return self.req_id

    def is_finished(self):
        return self.finished


class MetalNativeModelRunner(OmniConnectorModelRunnerMixin):
    def __init__(self, vllm_config, device):
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.device = device
        self.model = None
        self.kv_group_ids = {}
        self.requests = {}
        self.model_intermediate_buffer = {}
        self.input_batch = SimpleNamespace(req_ids=[], req_id_to_index={})
        self._async_chunk = bool(getattr(self.model_config, "async_chunk", False))
        self._omni_data_plane = (
            OmniRunnerDataPlane(self.vllm_config, self.model_config)
            if uses_native_mrv2_data_plane(
                self.model_config,
                use_v2_model_runner=bool(getattr(self.model_config, "use_v2_model_runner", False)),
            )
            else None
        )
        if self._omni_data_plane is None:
            self.init_omni_connectors(self.model_config)
        self.sampler = Sampler()
        self.is_generation = getattr(self.model_config, "worker_type", None) == "generation"
        self._forward_sig_cache = None
        self._sample_sig_cache = None
        self._greedy_sampling_cache = {}
        self._logitsprocs = LogitsProcessors()
        self._has_aot_quantized_layers = False
        self._pending_draft_token_ids = None
        spec_cfg = getattr(self.vllm_config, "speculative_config", None)
        self._spec_proposer = (
            NgramDraftProposer(
                num_speculative_tokens=int(spec_cfg.num_speculative_tokens),
                prompt_lookup_max=int(getattr(spec_cfg, "prompt_lookup_max", None) or 4),
                prompt_lookup_min=int(getattr(spec_cfg, "prompt_lookup_min", None) or 1),
            )
            if spec_cfg is not None and getattr(spec_cfg, "method", None) == "ngram"
            else None
        )

    def take_draft_token_ids(self):
        drafts = self._pending_draft_token_ids
        self._pending_draft_token_ids = None
        return drafts

    def _has_stateful_model_hooks(self):
        model = self.model
        if self.is_generation:
            return True
        if model is None:
            return False
        return bool(
            callable(getattr(model, "preprocess", None))
            or callable(getattr(model, "preprocess_batch", None))
            or callable(getattr(model, "prepare_runner_inputs", None))
            or (
                callable(getattr(model, "postprocess", None))
                and getattr(model, "has_postprocess", True)
            )
        )

    def _forward_signature_info(self):
        forward = self.model.forward
        cached = self._forward_sig_cache
        if cached is not None and cached[0] == forward:
            return cached[1], cached[2]
        sig = inspect.signature(forward)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        param_names = frozenset(sig.parameters)
        self._forward_sig_cache = (forward, has_var_kw, param_names)
        return has_var_kw, param_names

    def set_omni_connector_output_sink(self, sink):
        if self._omni_data_plane is not None:
            self._omni_data_plane.set_omni_connector_output_sink(sink)
            return
        super().set_omni_connector_output_sink(sink)

    def release_omni_shm_resources(self, request_ids):
        if self._omni_data_plane is None:
            return 0
        return self._omni_data_plane.release_shm_resources(request_ids)

    def shutdown_omni_connectors(self):
        plane = getattr(self, "_omni_data_plane", None)
        if plane is not None:
            self._omni_data_plane = None
            plane.close()
            return
        if getattr(self, "_omni_connector_initialized", False) or hasattr(self, "_stop_event"):
            super().shutdown_omni_connectors()

    def _prepare_native_data_plane(self, scheduler_output):
        plane = self._omni_data_plane
        if plane is None:
            return
        for request_data in scheduler_output.scheduled_new_reqs:
            if is_warmup_request(request_data.req_id):
                continue
            plane.register_request(request_data)
        plane.register_receivers(list(getattr(scheduler_output, "pending_input_registrations", [])))
        if not self._async_chunk:
            plane.recv_full_payload_inputs(scheduler_output)
        discarded_req_ids = set(getattr(scheduler_output, "discarded_req_ids", set()) or ())
        natural_terminal_req_ids = set(
            getattr(scheduler_output, "data_plane_terminal_req_ids", set())
        ).difference(discarded_req_ids)
        aborted_req_ids = set(scheduler_output.finished_req_ids).difference(
            natural_terminal_req_ids
        )
        if natural_terminal_req_ids:
            plane.request_terminal(natural_terminal_req_ids)
        if aborted_req_ids:
            plane.abort_requests(aborted_req_ids)

    def _merge_intermediate_buffer(self, rid, updates):
        target = self.model_intermediate_buffer.setdefault(rid, {})
        for key, value in updates.items():
            if isinstance(value, dict):
                sub = target.get(key)
                if not isinstance(sub, dict):
                    sub = {}
                    target[key] = sub
                sub.update(value)
            else:
                target[key] = value

    def _sync_native_data_plane_payloads(self, scheduler_output):
        plane = self._omni_data_plane
        if plane is None:
            return
        for rid in scheduler_output.num_scheduled_tokens:
            if rid not in self.requests:
                continue
            payload = plane.pop_local_stage_payload(rid)
            if isinstance(payload, dict) and payload:
                self._merge_intermediate_buffer(rid, payload)
                self.requests[rid].additional_information_cpu = self.model_intermediate_buffer[rid]

    def load_model(self):
        with set_current_vllm_config(self.vllm_config):
            self.model = get_model(vllm_config=self.vllm_config)
        if any(p.device.type != self.device.type for p in self.model.parameters()):
            raise RuntimeError("native model weights were not loaded onto the target device")
        if self.device.type == "mps":
            adapt_mps_capture_queries(self.model)
        if self.vllm_config.cache_config.enable_prefix_caching and self._has_stateful_model_hooks():
            raise NotImplementedError(
                "native Metal model-state prefix caching is not yet implemented"
            )
        if self._spec_proposer is not None and (
            self._has_stateful_model_hooks() or getattr(self.model, "prefer_model_sampler", False)
        ):
            raise NotImplementedError(
                "native Metal speculative decoding is unsupported for stateful Omni models"
            )
        configure_model_quantization(self.model, self.vllm_config, runtime="torch")
        self._has_aot_quantized_layers = any(
            getattr(m, "_aot_backend", False) for m in self.model.modules()
        )

    def _output(
        self,
        ids,
        sampled,
        payloads,
        *,
        full_payload_token_ranges=None,
        pending_generation_req_ids=None,
    ):
        inter_stage, multimodal = (
            partition_payload_list(payloads) if self._async_chunk else (payloads, payloads)
        )
        # Only the client wire field is tensor-only; preserve inter-stage payload types.
        if multimodal is not None:
            multimodal = [
                _ensure_tensor_values(payload) if payload is not None else None
                for payload in multimodal
            ]
            for payload in multimodal:
                self._validate_payload(payload)
        result = OmniModelRunnerOutput(
            req_ids=ids,
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=None,
            multimodal_outputs=multimodal,
            inter_stage_outputs=inter_stage,
            num_nans_in_logits={},
            sampled_token_ids_materialized=True,
        )
        if full_payload_token_ranges is not None:
            result.full_payload_token_ranges = full_payload_token_ranges
        if pending_generation_req_ids is not None:
            result.pending_generation_req_ids = pending_generation_req_ids
        plane = self._omni_data_plane
        if plane is not None:
            if ids:
                plane.reserve_outputs(result.req_ids)
                plane.publish_output(result)
            result.omni_connector_output = plane.get_omni_connector_output()
        else:
            result.omni_connector_output = self.get_omni_connector_output()
        return result

    def _update_states(self, scheduler_output):
        plane = self._omni_data_plane
        if plane is not None:
            self._prepare_native_data_plane(scheduler_output)
        finished = scheduler_output.finished_req_ids
        for rid in finished:
            state = self.requests.get(rid)
            if state is not None:
                state.finished = True
        if plane is None:
            self.flush_full_payload_outputs(finished)
        on_finished = getattr(self.model, "on_requests_finished", None)
        if finished and callable(on_finished):
            on_finished(finished)
        for rid in finished:
            if plane is None:
                self.cleanup_finished_request(rid)
            self.requests.pop(rid, None)
            self.model_intermediate_buffer.pop(rid, None)
        for data in scheduler_output.scheduled_new_reqs:
            params = data.sampling_params
            if data.mm_features or getattr(data, "prompt_embeds", None) is not None:
                raise NotImplementedError(
                    "native runner does not yet support encoder multimodal inputs"
                )
            if getattr(data, "lora_request", None) is not None:
                raise NotImplementedError("native Metal runner does not support LoRA")
            if params is not None and (
                params.logprobs is not None or params.prompt_logprobs is not None
            ):
                raise NotImplementedError("native Metal logprobs are not yet supported")
            if params is not None and params.structured_outputs is not None:
                raise NotImplementedError("native Metal structured decoding is not yet supported")
            state = NativeRequestState(
                data.req_id,
                list(data.prompt_token_ids or []),
                params,
                data.block_ids,
                data.num_computed_tokens,
            )
            state.external_req_id = getattr(data, "external_req_id", None) or data.req_id
            if params is not None and params.seed is not None:
                state.generator = torch.Generator(device=self.device).manual_seed(params.seed)
            self.requests[data.req_id] = state
            info = (
                deserialize_additional_information(getattr(data, "additional_information", None))
                or {}
            )
            if data.num_computed_tokens > 0 and (self._has_stateful_model_hooks() or info):
                raise NotImplementedError(
                    "native Metal model-state prefix caching is not yet implemented"
                )
            self.model_intermediate_buffer[data.req_id] = info
            state.additional_information_cpu = info
        cached = scheduler_output.scheduled_cached_reqs
        resumed_req_ids = getattr(cached, "resumed_req_ids", ())
        for i, rid in enumerate(cached.req_ids):
            state = self.requests[rid]
            state.num_computed_tokens = cached.num_computed_tokens[i]
            prompt = getattr(cached, "prompt_token_ids", {}).get(rid)
            if prompt is not None:
                state.prompt_token_ids = list(prompt)
            info = getattr(cached, "additional_information", {}).get(rid)
            if info is not None:
                self.model_intermediate_buffer[rid] = deserialize_additional_information(info)
                state.additional_information_cpu = self.model_intermediate_buffer[rid]
            elif self.is_generation and prompt is not None:
                self.model_intermediate_buffer[rid] = {}
                state.additional_information_cpu = self.model_intermediate_buffer[rid]
            new_blocks = cached.new_block_ids[i]
            if new_blocks is not None:
                if rid in resumed_req_ids:
                    state.block_ids = new_blocks
                else:
                    state.block_ids = tuple(
                        a + b for a, b in zip(state.block_ids, new_blocks, strict=True)
                    )
        if plane is not None:
            self._sync_native_data_plane_payloads(scheduler_output)
        else:
            if self._async_chunk:
                for request in getattr(scheduler_output, "pending_input_registrations", []):
                    self.register_chunk_recv(request)
                self.recv_chunk()
            self.recv_full_payload_inputs(scheduler_output)
            with self._lock:
                local_payloads = {
                    rid: dict(payload) for rid, payload in self._local_stage_payload_cache.items()
                }
            for rid, payload in local_payloads.items():
                if rid in self.requests:
                    self.model_intermediate_buffer[rid] = payload
                    self.requests[rid].additional_information_cpu = payload
        if finished and not self.requests and self.device.type == "mps":
            MetalOmniPlatform.empty_cache()

    def _sampling_metadata(self, ids, vocab_size):
        params = [self.requests[rid].sampling_params for rid in ids]

        def tensor(values):
            return torch.tensor(values, dtype=torch.float32, device=self.device)

        histories = [self.requests[rid].output_token_ids for rid in ids]
        no_penalties = all(
            p.frequency_penalty == 0 and p.presence_penalty == 0 and p.repetition_penalty == 1
            for p in params
        )
        prompts = None
        if not no_penalties:
            prompt_lists = [self.requests[rid].prompt_token_ids for rid in ids]
            prompts = torch.full(
                (len(ids), max(map(len, prompt_lists))),
                vocab_size,
                dtype=torch.long,
                device=self.device,
            )
            for i, prompt in enumerate(prompt_lists):
                prompts[i, : len(prompt)] = torch.tensor(prompt, device=self.device).clamp(
                    max=vocab_size
                )
        allowed = None
        if any(p.allowed_token_ids is not None for p in params):
            allowed = torch.zeros((len(ids), vocab_size), dtype=torch.bool, device=self.device)
            for i, p in enumerate(params):
                if p.allowed_token_ids is not None:
                    if any(token < 0 or token >= vocab_size for token in p.allowed_token_ids):
                        raise ValueError("allowed token outside model vocabulary")
                    allowed[i].fill_(True)
                    allowed[i, p.allowed_token_ids] = False
        all_greedy = all(p.temperature == 0 for p in params)
        if (
            all_greedy
            and no_penalties
            and allowed is None
            and not any(p.bad_words_token_ids for p in params)
            and all(self.requests[rid].generator is None for rid in ids)
        ):
            cache_key = (len(ids), vocab_size, self.device)
            cached = self._greedy_sampling_cache.get(cache_key)
            if cached is None:
                zeros = torch.zeros(len(ids), dtype=torch.float32, device=self.device)
                ones = torch.ones(len(ids), dtype=torch.float32, device=self.device)
                top_k = torch.full((len(ids),), vocab_size, dtype=torch.int32, device=self.device)
                cached = (zeros, ones, top_k)
                self._greedy_sampling_cache[cache_key] = cached
            zeros, ones, top_k = cached
            return SamplingMetadata(
                temperature=zeros,
                all_greedy=True,
                all_random=False,
                top_p=ones,
                top_k=top_k,
                generators={},
                max_num_logprobs=None,
                no_penalties=True,
                prompt_token_ids=None,
                frequency_penalties=zeros,
                presence_penalties=zeros,
                repetition_penalties=ones,
                output_token_ids=histories,
                allowed_token_ids_mask=None,
                bad_words_token_ids={},
                logitsprocs=self._logitsprocs,
            )
        return SamplingMetadata(
            temperature=tensor([p.temperature for p in params]),
            all_greedy=all_greedy,
            all_random=all(p.temperature > 0 for p in params),
            top_p=tensor([p.top_p for p in params]),
            top_k=torch.tensor(
                [vocab_size if p.top_k <= 0 else min(p.top_k, vocab_size) for p in params],
                dtype=torch.int32,
                device=self.device,
            ),
            generators={
                i: self.requests[rid].generator
                for i, rid in enumerate(ids)
                if self.requests[rid].generator is not None
            },
            max_num_logprobs=None,
            no_penalties=no_penalties,
            prompt_token_ids=prompts,
            frequency_penalties=tensor([p.frequency_penalty for p in params]),
            presence_penalties=tensor([p.presence_penalty for p in params]),
            repetition_penalties=tensor([p.repetition_penalty for p in params]),
            output_token_ids=histories,
            allowed_token_ids_mask=allowed,
            bad_words_token_ids={
                i: p.bad_words_token_ids for i, p in enumerate(params) if p.bad_words_token_ids
            },
            logitsprocs=self._logitsprocs,
        )

    @staticmethod
    def _validate_payload(value):
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            if not torch.isfinite(value).all():
                raise ValueError("native model emitted non-finite payload")
        elif isinstance(value, dict):
            for item in value.values():
                MetalNativeModelRunner._validate_payload(item)
        elif isinstance(value, list | tuple):
            for item in value:
                MetalNativeModelRunner._validate_payload(item)

    @torch.inference_mode()
    def execute_model(self, scheduler_output):
        with autorelease_pool():
            return self._execute_model_step(scheduler_output)

    def _execute_model_step(self, scheduler_output):
        self._update_states(scheduler_output)
        ids = [rid for rid, count in scheduler_output.num_scheduled_tokens.items() if count > 0]
        if not ids:
            return self._output([], [], [])
        self.input_batch.req_ids = ids
        self.input_batch.req_id_to_index = {rid: i for i, rid in enumerate(ids)}
        tokens, positions, starts, lengths = [], [], [0], []
        token_ranges = {}
        scheduled_spec = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
        for rid in ids:
            state = self.requests[rid]
            count = scheduler_output.num_scheduled_tokens[rid]
            begin = state.num_computed_tokens
            spec_tokens = list(scheduled_spec.get(rid) or ())
            normal_count = count - len(spec_tokens)
            if normal_count <= 0:
                raise RuntimeError("scheduled speculative tokens exceed scheduled token count")
            history = state.prompt_token_ids + state.output_token_ids
            segment = history[begin : begin + normal_count]
            if len(segment) != normal_count:
                if self.is_generation and not history and begin == 0 and normal_count == 1:
                    segment = [0]
                else:
                    raise RuntimeError("scheduler scheduled tokens missing from request state")
            if spec_tokens:
                segment = segment + spec_tokens
            tokens.extend(segment)
            positions.extend(range(begin, begin + count))
            starts.append(len(tokens))
            lengths.append(begin + count)
            token_ranges[rid] = (begin, begin + count)
        packed_inputs = torch.tensor([tokens, positions], dtype=torch.long, device=self.device)
        input_ids = packed_inputs[0]
        position_ids = packed_inputs[1]
        has_var_kw, forward_params = self._forward_signature_info()
        make_output = getattr(self.model, "make_omni_output", None)
        use_decode_metadata = bool(getattr(self.model, "supports_omni_decode_step_metadata", False))
        need_query_starts = (
            use_decode_metadata
            or callable(make_output)
            or has_var_kw
            or "omni_query_start_loc" in forward_params
        )
        query_starts = (
            torch.tensor(starts, dtype=torch.int32, device=self.device)
            if need_query_starts
            else None
        )
        preprocess_batch = getattr(self.model, "preprocess_batch", None)
        if callable(preprocess_batch):
            with set_current_vllm_config(self.vllm_config):
                preprocess_batch(
                    req_ids=ids,
                    model_intermediate_buffer=self.model_intermediate_buffer,
                    device=self.device,
                )
        info = [self.model_intermediate_buffer[rid] for rid in ids]
        inputs_embeds = None
        preprocess = getattr(self.model, "preprocess", None)
        if callable(preprocess):
            embedding_rows = []
            with set_current_vllm_config(self.vllm_config):
                for i, rid in enumerate(ids):
                    begin, end = starts[i : i + 2]
                    state = self.requests[rid]
                    request_info = dict(info[i])
                    request_info.update(
                        _omni_is_prefill=state.num_computed_tokens < len(state.prompt_token_ids),
                        _omni_max_tokens=getattr(state.sampling_params, "max_tokens", None),
                        _omni_seed=getattr(state.sampling_params, "seed", None),
                    )
                    new_ids, embeds, updates = preprocess(
                        input_ids=input_ids[begin:end], input_embeds=None, **request_info
                    )
                    if len(new_ids) != end - begin or len(embeds) != end - begin:
                        raise ValueError("model preprocess changed scheduled token count")
                    if "mtp_inputs" in updates:
                        raise NotImplementedError(
                            "native Metal auxiliary talker-MTP execution is not yet supported"
                        )
                    input_ids[begin:end] = new_ids
                    embedding_rows.append(embeds)
                    for key, value in updates.items():
                        if isinstance(value, dict):
                            info[i].setdefault(key, {}).update(value)
                        else:
                            info[i][key] = value
            inputs_embeds = torch.cat(embedding_rows, dim=0)
        prepare = getattr(self.model, "prepare_runner_inputs", None)
        if callable(prepare):
            prepare_kwargs = dict(
                req_ids=ids,
                num_computed_tokens=[self.requests[rid].num_computed_tokens for rid in ids],
                num_scheduled_tokens=[b - a for a, b in zip(starts[:-1], starts[1:], strict=True)],
                input_ids=input_ids,
                positions=position_ids,
                inputs_embeds=inputs_embeds,
                input_ids_buffer=input_ids,
            )
            if getattr(self.model, "accepts_runner_sampling_extra_args", False):
                prepare_kwargs.update(
                    sampling_extra_args=[
                        self.requests[rid].sampling_params.extra_args or {} for rid in ids
                    ],
                    discard_mask=[
                        lengths[i] < len(self.requests[rid].prompt_token_ids)
                        for i, rid in enumerate(ids)
                    ],
                )
            with set_current_vllm_config(self.vllm_config):
                input_ids, position_ids = prepare(**prepare_kwargs)
            if any(
                not isinstance(tensor, torch.Tensor)
                or tensor.shape != (len(tokens),)
                or tensor.device.type != self.device.type
                or (self.device.index is not None and tensor.device.index != self.device.index)
                or tensor.dtype not in (torch.int32, torch.int64)
                for tensor in (input_ids, position_ids)
            ):
                raise ValueError(
                    "model prepare_runner_inputs changed scheduled token shape/device/dtype"
                )
        kwargs = dict(
            input_ids=input_ids,
            positions=position_ids,
            intermediate_tensors=None,
            inputs_embeds=inputs_embeds,
            runtime_additional_information=info,
            model_intermediate_buffer=info,
            seq_token_counts=[b - a for a, b in zip(starts[:-1], starts[1:], strict=True)],
            omni_query_start_loc=query_starts,
            req_ids=ids,
        )
        update = getattr(self.model, "update_decode_step_metadata", None)
        finish_decode = getattr(self.model, "finish_decode_step_forward", None)
        if use_decode_metadata and callable(update):
            update(
                input_ids=input_ids,
                positions=position_ids,
                omni_query_start_loc=query_starts,
                req_ids=ids,
            )
        group_metadata = {}
        context = {}
        for name, group in self.kv_group_ids.items():
            meta = group_metadata.get(group)
            if meta is None:
                meta = MetalAttentionMetadata(
                    starts, lengths, [self.requests[rid].block_ids[group] for rid in ids]
                )
                group_metadata[group] = meta
            context[name] = meta
        with (
            set_current_vllm_config(self.vllm_config),
            set_forward_context(context, self.vllm_config, num_tokens=len(tokens)),
        ):
            forward_kwargs = (
                kwargs
                if has_var_kw
                else {key: value for key, value in kwargs.items() if key in forward_params}
            )
            try:
                if self._has_aot_quantized_layers:
                    from vllm_omni_metal.ops.aot_kernels import step_quantized_finite_scope

                    with step_quantized_finite_scope(self.device):
                        output = self.model(**forward_kwargs)
                else:
                    output = self.model(**forward_kwargs)
            finally:
                if use_decode_metadata and callable(finish_decode):
                    finish_decode()
            if isinstance(output, OmniOutput):
                hidden = output.text_hidden_states
            else:
                hidden = output
            if callable(make_output) and (
                not self.is_generation or not isinstance(output, OmniOutput)
            ):
                # Model-owned sampling may append terminal audio to this step's payload.
                output = make_output(output, **kwargs)
            sampled = [[] for _ in ids]
            if not self.is_generation:
                has_spec_verify = any(scheduled_spec.get(rid) for rid in ids)
                if has_spec_verify:
                    sampled = []
                    for i, rid in enumerate(ids):
                        state = self.requests[rid]
                        params = state.sampling_params
                        spec_tokens = list(scheduled_spec.get(rid) or ())
                        end = starts[i + 1]
                        if spec_tokens:
                            k = len(spec_tokens)
                            req_logits = self.model.compute_logits(hidden[end - k - 1 : end])
                            if params.logit_bias:
                                for token, bias in params.logit_bias.items():
                                    if token < 0 or token >= req_logits.shape[-1]:
                                        raise ValueError(
                                            "logit bias token outside model vocabulary"
                                        )
                                    req_logits[:, token] += bias
                            if len(state.output_token_ids) < params.min_tokens:
                                stops = [
                                    token
                                    for token in params.all_stop_token_ids
                                    if 0 <= token < req_logits.shape[-1]
                                ]
                                for step_idx in range(k + 1):
                                    if len(state.output_token_ids) + step_idx < params.min_tokens:
                                        req_logits[step_idx, stops] = float("-inf")
                            if params.temperature == 0:
                                accepted = verify_draft_tokens_greedy(req_logits, spec_tokens)
                            else:
                                accepted = verify_draft_tokens_stochastic(
                                    req_logits,
                                    spec_tokens,
                                    temperature=params.temperature,
                                    top_p=params.top_p,
                                    top_k=params.top_k,
                                    generator=state.generator,
                                )
                            sampled.append(accepted)
                        else:
                            req_logits = self.model.compute_logits(hidden[end - 1 : end])
                            req_meta = self._sampling_metadata([rid], req_logits.shape[-1])
                            req_sample = self.sampler(req_logits, req_meta)
                            sampled.append(req_sample.sampled_token_ids[0].cpu().tolist())
                    for rid, row in zip(ids, sampled, strict=True):
                        self.requests[rid].output_token_ids.extend(row)
                else:
                    if len(ids) == 1:
                        sample_hidden = hidden[-1:]
                    elif starts[-1] == len(ids):
                        sample_hidden = hidden
                    else:
                        sample_hidden = hidden[
                            torch.tensor([end - 1 for end in starts[1:]], device=self.device)
                        ]
                    logits = self.model.compute_logits(sample_hidden)
                    metadata = self._sampling_metadata(ids, logits.shape[-1])
                    for i, rid in enumerate(ids):
                        state = self.requests[rid]
                        params = state.sampling_params
                        if params.logit_bias:
                            for token, bias in params.logit_bias.items():
                                if token < 0 or token >= logits.shape[-1]:
                                    raise ValueError("logit bias token outside model vocabulary")
                                logits[i, token] += bias
                        if len(state.output_token_ids) < params.min_tokens:
                            stops = [
                                token
                                for token in params.all_stop_token_ids
                                if 0 <= token < logits.shape[-1]
                            ]
                            logits[i, stops] = float("-inf")
                    self.input_batch.sampling_metadata = metadata
                    if getattr(self.model, "prefer_model_sampler", False):
                        model_sample = self.model.sample
                        sample_cached = self._sample_sig_cache
                        if sample_cached is not None and sample_cached[0] == model_sample:
                            has_sample_text = sample_cached[1]
                        else:
                            has_sample_text = (
                                "sample_text" in inspect.signature(model_sample).parameters
                            )
                            self._sample_sig_cache = (model_sample, has_sample_text)
                        if has_sample_text:
                            sample_method = model_sample

                            def sample_with_text(logits, sampling_metadata, **kwargs):
                                kwargs["sample_text"] = lambda text_logits: self.sampler(
                                    text_logits, sampling_metadata
                                ).sampled_token_ids
                                return sample_method(logits, sampling_metadata, **kwargs)

                            model_sample = sample_with_text
                        sample = call_model_sampler(
                            self.model,
                            model_sample,
                            logits,
                            metadata,
                            input_batch=self.input_batch,
                            requests=self.requests,
                        )
                        if isinstance(sample, torch.Tensor):
                            from vllm.v1.outputs import SamplerOutput

                            if sample.ndim == 1:
                                sample = sample.unsqueeze(-1)
                            sample = SamplerOutput(
                                sampled_token_ids=sample,
                                logprobs_tensors=None,
                            )
                    else:
                        sample = self.sampler(logits, metadata)
                    sampled = sample.sampled_token_ids.cpu().tolist()
                    for rid, row in zip(ids, sampled, strict=True):
                        self.requests[rid].output_token_ids.extend(row)
                if self._spec_proposer is not None:
                    from vllm.v1.outputs import DraftTokenIds

                    draft_lists = []
                    for i, rid in enumerate(ids):
                        state = self.requests[rid]
                        if lengths[i] >= len(state.prompt_token_ids):
                            draft_lists.append(
                                self._spec_proposer.propose(
                                    state.prompt_token_ids + state.output_token_ids
                                )
                            )
                        else:
                            draft_lists.append([])
                    self._pending_draft_token_ids = DraftTokenIds(
                        req_ids=list(ids),
                        draft_token_ids=draft_lists,
                    )
                post_sample = getattr(self.model, "post_sample_multimodal_outputs", None)
                if callable(post_sample) and isinstance(output, OmniOutput):
                    multimodal_outputs = post_sample(
                        req_ids=ids,
                        invalid_req_indices=[],
                        multimodal_outputs=output.multimodal_outputs,
                    )
                    if multimodal_outputs is not None:
                        finalize_multimodal = getattr(
                            self.model, "finalize_multimodal_outputs_from_cpu_snapshot", None
                        )
                        if callable(finalize_multimodal):
                            multimodal_outputs = finalize_multimodal(
                                build_mm_cpu(multimodal_outputs)
                            )
                        output = output._replace(multimodal_outputs=multimodal_outputs)
            postprocess = getattr(self.model, "postprocess", None)
            if callable(postprocess) and getattr(self.model, "has_postprocess", True):
                for i, rid in enumerate(ids):
                    updates = postprocess(
                        hidden[starts[i] : starts[i + 1]], **self.model_intermediate_buffer[rid]
                    )
                    for key, value in updates.items():
                        if isinstance(value, dict):
                            self.model_intermediate_buffer[rid].setdefault(key, {}).update(value)
                        else:
                            self.model_intermediate_buffer[rid][key] = value
        mm = output.multimodal_outputs if isinstance(output, OmniOutput) else None
        sparse_ids = resolve_sparse_mm_req_ids(mm)
        sparse = sparse_ids is not None
        sparse_index = {rid: i for i, rid in enumerate(sparse_ids or [])}
        if any(rid not in ids for rid in sparse_index):
            raise ValueError("sparse multimodal output refers to an unscheduled request")
        flat_mm = flatten_payload(mm) if mm else {}
        if sparse:
            for key, value in flat_mm.items():
                if key not in ("meta.req_id", "meta.sparse_audio") and isinstance(value, list):
                    if len(value) != len(sparse_ids):
                        raise ValueError(
                            "sparse multimodal payload length does not match request ids"
                        )
        mm_cpu = build_mm_cpu(flat_mm)
        include_hidden = (
            not sparse
            and not self.is_generation
            and getattr(self.model, "omni_pooler_payload_include_hidden", True)
        )
        hidden_cpu = hidden.detach().cpu().contiguous() if include_hidden else None
        payloads = []
        for i, rid in enumerate(ids):
            begin, end = starts[i : i + 2]
            if not sparse and not mm_cpu:
                payload = {}
            else:
                payload = (
                    {}
                    if sparse and rid not in sparse_index
                    else build_omni_mm_payload(
                        combined_multimodal_outputs=None,
                        mm_cpu=mm_cpu,
                        rid=rid,
                        idx=i,
                        start=begin,
                        end=end,
                        audio_sparse_output=sparse,
                        sparse_mm_index=sparse_index,
                        hidden_seq_len=len(tokens),
                        scheduled_seq_len=len(tokens),
                    )
                )
            if include_hidden:
                payload["hidden_states"] = hidden_cpu[begin:end]
            payloads.append(snapshot_mm_payload(payload))
        for payload in payloads:
            self._validate_payload(payload)
        if (
            self._omni_data_plane is None
            and not self._async_chunk
            and self._should_accumulate_full_payload_output()
        ):
            for rid, payload in zip(ids, payloads, strict=True):
                self.accumulate_full_payload_output(rid, payload, self.requests[rid])
        pending_generation_req_ids = None
        if self.is_generation:
            get_pending = getattr(self.model, "get_pending_generation_request_ids", None)
            if callable(get_pending):
                pending_generation_req_ids = set(ids).intersection(get_pending())
        return self._output(
            ids,
            sampled,
            payloads,
            full_payload_token_ranges=(
                token_ranges
                if self._omni_data_plane is not None
                and not self._async_chunk
                and not self.is_generation
                else None
            ),
            pending_generation_req_ids=pending_generation_req_ids,
        )
