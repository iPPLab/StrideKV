################################################################################
#
# Copyright 2024 ByteDance Ltd. and/or its affiliates. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
################################################################################

from .registry import resolve_model_spec


def choose_model_class(model_name):
    spec = resolve_model_spec(model_name)
    family = spec.family
    if spec.key == 'qwen2_7b':
        from .qwen import ShadowKVQwen2
        return ShadowKVQwen2
    if family == 'qwen2':
        from .qwen import Qwen
        return Qwen
    if family == 'llama':
        from .llama import Llama

        return Llama
    if family == 'glm':
        from .glm import GLM

        return GLM
    raise ValueError(f"No implementation for model family {family!r}")
