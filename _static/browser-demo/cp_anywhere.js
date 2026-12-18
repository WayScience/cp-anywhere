/* @ts-self-types="./cp_anywhere.d.ts" */

/**
 * A parsed pipeline that can process multiple image sets in one WASM instance.
 */
export class CppipePipeline {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        CppipePipelineFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_cppipepipeline_free(ptr, 0);
    }
    /**
     * @param {string} text
     */
    constructor(text) {
        const ptr0 = passStringToWasm0(text, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.cppipepipeline_new(ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        CppipePipelineFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Inspect translated settings, including explicit save/export descriptors.
     * @returns {string}
     */
    plan() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.cppipepipeline_plan(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free_command_export(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * Process one field. This call does not modify the parsed pipeline.
     * @param {string} images_json
     * @param {Float64Array | number[]} pixels
     * @returns {string}
     */
    run(images_json, pixels) {
        let deferred4_0;
        let deferred4_1;
        try {
            let ptr0, len0, ptr1, len1;
            try {
                ptr0 = passStringToWasm0(images_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
                len0 = WASM_VECTOR_LEN;
                ptr1 = passArrayF64ToWasm0(pixels, wasm.__wbindgen_malloc_command_export);
                len1 = WASM_VECTOR_LEN;
            } catch (e) {
                if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 8, 8); }
                if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 1, 1); }
                throw e;
            }
            const ret = wasm.cppipepipeline_run(this.__wbg_ptr, ptr0, len0, ptr1, len1);
            var ptr3 = ret[0];
            var len3 = ret[1];
            if (ret[3]) {
                ptr3 = 0; len3 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred4_0 = ptr3;
            deferred4_1 = len3;
            return getStringFromWasm0(ptr3, len3);
        } finally {
            wasm.__wbindgen_free_command_export(deferred4_0, deferred4_1, 1);
        }
    }
    /**
     * Process one field with optional rules text and last-image-set marker.
     * @param {string} images_json
     * @param {Float64Array | number[]} pixels
     * @param {string} options_json
     * @returns {string}
     */
    run_with_options(images_json, pixels, options_json) {
        let deferred5_0;
        let deferred5_1;
        try {
            let ptr0, len0, ptr1, len1, ptr2, len2;
            try {
                ptr0 = passStringToWasm0(images_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
                len0 = WASM_VECTOR_LEN;
                ptr1 = passArrayF64ToWasm0(pixels, wasm.__wbindgen_malloc_command_export);
                len1 = WASM_VECTOR_LEN;
                ptr2 = passStringToWasm0(options_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
                len2 = WASM_VECTOR_LEN;
            } catch (e) {
                if (ptr2) { wasm.__wbindgen_free_command_export(ptr2, len2 * 1, 1); }
                if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 8, 8); }
                if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 1, 1); }
                throw e;
            }
            const ret = wasm.cppipepipeline_run_with_options(this.__wbg_ptr, ptr0, len0, ptr1, len1, ptr2, len2);
            var ptr4 = ret[0];
            var len4 = ret[1];
            if (ret[3]) {
                ptr4 = 0; len4 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred5_0 = ptr4;
            deferred5_1 = len4;
            return getStringFromWasm0(ptr4, len4);
        } finally {
            wasm.__wbindgen_free_command_export(deferred5_0, deferred5_1, 1);
        }
    }
}
if (Symbol.dispose) CppipePipeline.prototype[Symbol.dispose] = CppipePipeline.prototype.free;

/**
 * A projection of a table to two dimensions. `coordinates` is a flat
 * `Float64Array` of `(x, y)` pairs, one per row.
 */
export class FeatureProjection {
    static __wrap(ptr) {
        const obj = Object.create(FeatureProjection.prototype);
        obj.__wbg_ptr = ptr;
        FeatureProjectionFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        FeatureProjectionFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_featureprojection_free(ptr, 0);
    }
    /**
     * @returns {Float64Array}
     */
    get coordinates() {
        const ret = wasm.featureprojection_coordinates(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free_command_export(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * The fitted UMAP curve `[a, b]`, or an empty array for PCA.
     * @returns {Float64Array}
     */
    get curve() {
        const ret = wasm.featureprojection_curve(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free_command_export(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {number | undefined}
     */
    get epochs() {
        const ret = wasm.featureprojection_epochs(this.__wbg_ptr);
        return ret === Number.MAX_SAFE_INTEGER ? undefined : ret;
    }
    /**
     * Share of variance on each axis, or an empty array for UMAP.
     * @returns {Float64Array}
     */
    get explained() {
        const ret = wasm.featureprojection_explained(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free_command_export(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * Input columns that were used.
     * @returns {Uint32Array}
     */
    get kept() {
        const ret = wasm.featureprojection_kept(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free_command_export(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * @returns {number | undefined}
     */
    get neighbors() {
        const ret = wasm.featureprojection_neighbors(this.__wbg_ptr);
        return ret === Number.MAX_SAFE_INTEGER ? undefined : ret;
    }
    /**
     * Kept columns, the best match to the plot axes first.
     * @returns {Uint32Array}
     */
    get ranked() {
        const ret = wasm.featureprojection_ranked(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free_command_export(ret[0], ret[1] * 4, 4);
        return v1;
    }
}
if (Symbol.dispose) FeatureProjection.prototype[Symbol.dispose] = FeatureProjection.prototype.free;

/**
 * A set of registered models. Create one per page (or per worker).
 */
export class ModelRegistry {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        ModelRegistryFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_modelregistry_free(ptr, 0);
    }
    /**
     * Segment, then compare with labels you trust. Returns the report as JSON.
     * @param {string} settings_json
     * @param {Float32Array | number[]} primary
     * @param {Float32Array | number[] | null | undefined} secondary
     * @param {number} rows
     * @param {number} cols
     * @param {Uint32Array | number[]} expected
     * @returns {string}
     */
    checkReference(settings_json, primary, secondary, rows, cols, expected) {
        let deferred8_0;
        let deferred8_1;
        try {
            const val5 = +rows;
            const val6 = +cols;
            let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3;
            try {
                ptr0 = passStringToWasm0(settings_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
                len0 = WASM_VECTOR_LEN;
                ptr1 = passArrayF32ToWasm0(primary, wasm.__wbindgen_malloc_command_export);
                len1 = WASM_VECTOR_LEN;
                ptr2 = isLikeNone(secondary) ? 0 : passArrayF32ToWasm0(secondary, wasm.__wbindgen_malloc_command_export);
                len2 = WASM_VECTOR_LEN;
                ptr3 = passArray32ToWasm0(expected, wasm.__wbindgen_malloc_command_export);
                len3 = WASM_VECTOR_LEN;
            } catch (e) {
                if (ptr3) { wasm.__wbindgen_free_command_export(ptr3, len3 * 4, 4); }
                if (ptr2) { wasm.__wbindgen_free_command_export(ptr2, len2 * 4, 4); }
                if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 4, 4); }
                if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 1, 1); }
                throw e;
            }
            const ret = wasm.modelregistry_checkReference(this.__wbg_ptr, ptr0, len0, ptr1, len1, ptr2, len2, val5, val6, ptr3, len3);
            var ptr7 = ret[0];
            var len7 = ret[1];
            if (ret[3]) {
                ptr7 = 0; len7 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred8_0 = ptr7;
            deferred8_1 = len7;
            return getStringFromWasm0(ptr7, len7);
        } finally {
            wasm.__wbindgen_free_command_export(deferred8_0, deferred8_1, 1);
        }
    }
    /**
     * Drop anything staged.
     */
    clearStaged() {
        wasm.modelregistry_clearStaged(this.__wbg_ptr);
    }
    /**
     * One model's info as JSON; `digest` is needed when an id has several networks.
     * @param {string} model_id
     * @param {string | null} [digest]
     * @returns {string}
     */
    getJson(model_id, digest) {
        let deferred4_0;
        let deferred4_1;
        try {
            let ptr0, len0, ptr1, len1;
            try {
                ptr0 = passStringToWasm0(model_id, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
                len0 = WASM_VECTOR_LEN;
                ptr1 = isLikeNone(digest) ? 0 : passStringToWasm0(digest, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
                len1 = WASM_VECTOR_LEN;
            } catch (e) {
                if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 1, 1); }
                if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 1, 1); }
                throw e;
            }
            const ret = wasm.modelregistry_getJson(this.__wbg_ptr, ptr0, len0, ptr1, len1);
            var ptr3 = ret[0];
            var len3 = ret[1];
            if (ret[3]) {
                ptr3 = 0; len3 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred4_0 = ptr3;
            deferred4_1 = len3;
            return getStringFromWasm0(ptr3, len3);
        } finally {
            wasm.__wbindgen_free_command_export(deferred4_0, deferred4_1, 1);
        }
    }
    /**
     * Every registered model, as a JSON list.
     * @returns {string}
     */
    modelsJson() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.modelregistry_modelsJson(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free_command_export(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * `0` for any limit keeps its default.
     * @param {number} max_models
     * @param {number} max_pixels
     * @param {number} max_artifact_bytes
     */
    constructor(max_models, max_pixels, max_artifact_bytes) {
        const ret = wasm.modelregistry_new(max_models, max_pixels, max_artifact_bytes);
        this.__wbg_ptr = ret;
        ModelRegistryFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Register the bundled `nuclei` model from its pinned ONNX bytes.
     * @param {Uint8Array | number[]} onnx
     * @returns {string}
     */
    registerBuiltinNuclei(onnx) {
        let deferred3_0;
        let deferred3_1;
        try {
            const ptr0 = passArray8ToWasm0(onnx, wasm.__wbindgen_malloc_command_export);
            const len0 = WASM_VECTOR_LEN;
            const ret = wasm.modelregistry_registerBuiltinNuclei(this.__wbg_ptr, ptr0, len0);
            var ptr2 = ret[0];
            var len2 = ret[1];
            if (ret[3]) {
                ptr2 = 0; len2 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred3_0 = ptr2;
            deferred3_1 = len2;
            return getStringFromWasm0(ptr2, len2);
        } finally {
            wasm.__wbindgen_free_command_export(deferred3_0, deferred3_1, 1);
        }
    }
    /**
     * Register a model from its manifest text and the staged artifacts. The
     * staged bytes are released whether or not registration succeeds. Returns
     * the model's info as JSON.
     * @param {string} manifest_json
     * @returns {string}
     */
    register(manifest_json) {
        let deferred3_0;
        let deferred3_1;
        try {
            const ptr0 = passStringToWasm0(manifest_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            const len0 = WASM_VECTOR_LEN;
            const ret = wasm.modelregistry_register(this.__wbg_ptr, ptr0, len0);
            var ptr2 = ret[0];
            var len2 = ret[1];
            if (ret[3]) {
                ptr2 = 0; len2 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred3_0 = ptr2;
            deferred3_1 = len2;
            return getStringFromWasm0(ptr2, len2);
        } finally {
            wasm.__wbindgen_free_command_export(deferred3_0, deferred3_1, 1);
        }
    }
    /**
     * Segment one image (`Float32Array`, row-major). `settingsJson` names the
     * model and any settings that differ from its manifest.
     * @param {string} settings_json
     * @param {Float32Array | number[]} primary
     * @param {Float32Array | number[] | null | undefined} secondary
     * @param {number} rows
     * @param {number} cols
     * @returns {ModelSegmentation}
     */
    segment(settings_json, primary, secondary, rows, cols) {
        const val4 = +rows;
        const val5 = +cols;
        let ptr0, len0, ptr1, len1, ptr2, len2;
        try {
            ptr0 = passStringToWasm0(settings_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(primary, wasm.__wbindgen_malloc_command_export);
            len1 = WASM_VECTOR_LEN;
            ptr2 = isLikeNone(secondary) ? 0 : passArrayF32ToWasm0(secondary, wasm.__wbindgen_malloc_command_export);
            len2 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr2) { wasm.__wbindgen_free_command_export(ptr2, len2 * 4, 4); }
            if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.modelregistry_segment(this.__wbg_ptr, ptr0, len0, ptr1, len1, ptr2, len2, val4, val5);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ModelSegmentation.__wrap(ret[0]);
    }
    /**
     * Hold a model file's bytes under the manifest's artifact key
     * (`"network"`) until the next `register`.
     * @param {string} name
     * @param {Uint8Array | number[]} bytes
     */
    stageArtifact(name, bytes) {
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray8ToWasm0(bytes, wasm.__wbindgen_malloc_command_export);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 1, 1); }
            throw e;
        }
        wasm.modelregistry_stageArtifact(this.__wbg_ptr, ptr0, len0, ptr1, len1);
    }
}
if (Symbol.dispose) ModelRegistry.prototype[Symbol.dispose] = ModelRegistry.prototype.free;

/**
 * Labels from one run. `labels` is a row-major `Uint32Array`, 0 for
 * background and consecutive from 1; `effective` is the settings the run used,
 * as JSON, to save with the result.
 */
export class ModelSegmentation {
    static __wrap(ptr) {
        const obj = Object.create(ModelSegmentation.prototype);
        obj.__wbg_ptr = ptr;
        ModelSegmentationFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        ModelSegmentationFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_modelsegmentation_free(ptr, 0);
    }
    /**
     * @returns {number}
     */
    get cols() {
        const ret = wasm.modelsegmentation_cols(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {string}
     */
    get effective() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.modelsegmentation_effective(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free_command_export(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * @returns {Uint32Array}
     */
    get labels() {
        const ret = wasm.modelsegmentation_labels(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free_command_export(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * @returns {number}
     */
    get objectCount() {
        const ret = wasm.modelsegmentation_objectCount(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get rows() {
        const ret = wasm.modelsegmentation_rows(this.__wbg_ptr);
        return ret >>> 0;
    }
}
if (Symbol.dispose) ModelSegmentation.prototype[Symbol.dispose] = ModelSegmentation.prototype.free;

/**
 * The rows of one export. `summaryJson` holds everything but the bytes: the
 * image id, channels, image column name, and each row's scope, object id, box
 * and area. `imageBlob(i)` and `maskBlob(i)` are row `i`'s bytes, ready to
 * insert into a BLOB column.
 */
export class ObjectCropTable {
    static __wrap(ptr) {
        const obj = Object.create(ObjectCropTable.prototype);
        obj.__wbg_ptr = ptr;
        ObjectCropTableFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        ObjectCropTableFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_objectcroptable_free(ptr, 0);
    }
    /**
     * @param {number} index
     * @returns {Uint8Array}
     */
    imageBlob(index) {
        const ret = wasm.objectcroptable_imageBlob(this.__wbg_ptr, index);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free_command_export(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * @param {number} index
     * @returns {Uint8Array}
     */
    maskBlob(index) {
        const ret = wasm.objectcroptable_maskBlob(this.__wbg_ptr, index);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free_command_export(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * @returns {number}
     */
    get rowCount() {
        const ret = wasm.objectcroptable_rowCount(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {string}
     */
    get summaryJson() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.objectcroptable_summaryJson(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free_command_export(deferred1_0, deferred1_1, 1);
        }
    }
}
if (Symbol.dispose) ObjectCropTable.prototype[Symbol.dispose] = ObjectCropTable.prototype.free;

/**
 * Result of `identifyPrimaryObjects`. Exposed as typed-array/scalar
 * getters, not a JSON string: the label arrays are the same size as
 * the input image (unlike `measure()`'s much smaller per-object
 * feature output), so JSON-encoding them would be wasteful.
 */
export class SegmentationResult {
    static __wrap(ptr) {
        const obj = Object.create(SegmentationResult.prototype);
        obj.__wbg_ptr = ptr;
        SegmentationResultFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        SegmentationResultFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_segmentationresult_free(ptr, 0);
    }
    /**
     * @returns {number | undefined}
     */
    get guideThreshold() {
        const ret = wasm.segmentationresult_guideThreshold(this.__wbg_ptr);
        return ret[0] === 0 ? undefined : ret[1];
    }
    /**
     * @returns {Uint32Array}
     */
    get labels() {
        const ret = wasm.segmentationresult_labels(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free_command_export(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * @returns {number}
     */
    get objectCount() {
        const ret = wasm.segmentationresult_objectCount(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Fraction of the mask (the whole image when no mask is given)
     * classified as foreground by the raw pre-declump threshold
     * comparison -- before hole filling, declumping, watershed, or any
     * filtering. Exactly `1.0` means thresholding left no background at
     * all (e.g. a perfectly flat image), so any later declump/watershed
     * split is fragments of one undifferentiated blob. Diagnostic only;
     * it never affects labels. Matches the Python binding's
     * `pre_declump_foreground_fraction`.
     * @returns {number}
     */
    get preDeclumpForegroundFraction() {
        const ret = wasm.segmentationresult_preDeclumpForegroundFraction(this.__wbg_ptr);
        return ret;
    }
    /**
     * JSON object describing the object size that was used --
     * `{source, typicalDiameterPx, estimatedDiameterPx,
     * smoothingFilterSize, maximaSuppressionSize, minDiameter}` -- or
     * `null` when no size was configured. Set it with the `size_auto`,
     * `typical_diameter_px` and `pixel_size_um` fields of `config_json`.
     * Matches the Python binding's `SegmentationResult.size`.
     * @returns {string | undefined}
     */
    get sizeJson() {
        const ret = wasm.segmentationresult_sizeJson(this.__wbg_ptr);
        let v1;
        if (ret[0] !== 0) {
            v1 = getStringFromWasm0(ret[0], ret[1]);
            wasm.__wbindgen_free_command_export(ret[0], ret[1] * 1, 1);
        }
        return v1;
    }
    /**
     * @returns {Uint32Array}
     */
    get smallRemovedLabels() {
        const ret = wasm.segmentationresult_smallRemovedLabels(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free_command_export(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Per-pixel corrected thresholds (Adaptive scope only); `null` for
     * Global scope, matching the Python binding's `threshold_map=None`.
     * @returns {Float64Array | undefined}
     */
    get thresholdMap() {
        const ret = wasm.segmentationresult_thresholdMap(this.__wbg_ptr);
        let v1;
        if (ret[0] !== 0) {
            v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
            wasm.__wbindgen_free_command_export(ret[0], ret[1] * 8, 8);
        }
        return v1;
    }
    /**
     * @returns {number}
     */
    get threshold() {
        const ret = wasm.segmentationresult_threshold(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {Uint32Array}
     */
    get uneditedLabels() {
        const ret = wasm.segmentationresult_uneditedLabels(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free_command_export(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * JSON array of `{code, message, value}` observations about the
     * input or result (out-of-range pixels, a clamped threshold, no
     * background left, declumping with no size). `"[]"` when nothing
     * looks wrong. Diagnostic only; matches the Python binding's
     * `SegmentationResult.warnings`.
     * @returns {string}
     */
    get warningsJson() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.segmentationresult_warningsJson(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free_command_export(deferred1_0, deferred1_1, 1);
        }
    }
}
if (Symbol.dispose) SegmentationResult.prototype[Symbol.dispose] = SegmentationResult.prototype.free;

/**
 * Apply a saved configuration to new fields without searching.
 * @param {string} request_json
 * @param {Uint8Array | number[] | null} [stardist]
 * @param {Uint8Array | number[] | null} [instanseg_fcn]
 * @param {Uint8Array | number[] | null} [instanseg_classifier]
 * @param {Uint8Array | number[] | null} [cellpose]
 * @param {Uint8Array | number[] | null} [splinedist]
 * @param {Uint8Array | number[] | null} [splinedist_phi]
 * @returns {string}
 */
export function applyClassical(request_json, stardist, instanseg_fcn, instanseg_classifier, cellpose, splinedist, splinedist_phi) {
    let deferred9_0;
    let deferred9_1;
    try {
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, ptr6, len6;
        try {
            ptr0 = passStringToWasm0(request_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len0 = WASM_VECTOR_LEN;
            ptr1 = isLikeNone(stardist) ? 0 : passArray8ToWasm0(stardist, wasm.__wbindgen_malloc_command_export);
            len1 = WASM_VECTOR_LEN;
            ptr2 = isLikeNone(instanseg_fcn) ? 0 : passArray8ToWasm0(instanseg_fcn, wasm.__wbindgen_malloc_command_export);
            len2 = WASM_VECTOR_LEN;
            ptr3 = isLikeNone(instanseg_classifier) ? 0 : passArray8ToWasm0(instanseg_classifier, wasm.__wbindgen_malloc_command_export);
            len3 = WASM_VECTOR_LEN;
            ptr4 = isLikeNone(cellpose) ? 0 : passArray8ToWasm0(cellpose, wasm.__wbindgen_malloc_command_export);
            len4 = WASM_VECTOR_LEN;
            ptr5 = isLikeNone(splinedist) ? 0 : passArray8ToWasm0(splinedist, wasm.__wbindgen_malloc_command_export);
            len5 = WASM_VECTOR_LEN;
            ptr6 = isLikeNone(splinedist_phi) ? 0 : passArray8ToWasm0(splinedist_phi, wasm.__wbindgen_malloc_command_export);
            len6 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr6) { wasm.__wbindgen_free_command_export(ptr6, len6 * 1, 1); }
            if (ptr5) { wasm.__wbindgen_free_command_export(ptr5, len5 * 1, 1); }
            if (ptr4) { wasm.__wbindgen_free_command_export(ptr4, len4 * 1, 1); }
            if (ptr3) { wasm.__wbindgen_free_command_export(ptr3, len3 * 1, 1); }
            if (ptr2) { wasm.__wbindgen_free_command_export(ptr2, len2 * 1, 1); }
            if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.applyClassical(ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, ptr6, len6);
        var ptr8 = ret[0];
        var len8 = ret[1];
        if (ret[3]) {
            ptr8 = 0; len8 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred9_0 = ptr8;
        deferred9_1 = len8;
        return getStringFromWasm0(ptr8, len8);
    } finally {
        wasm.__wbindgen_free_command_export(deferred9_0, deferred9_1, 1);
    }
}

/**
 * Apply a same-shaped 2D illumination function without epsilon substitution.
 * Comparisons deliberately preserve NaN and signed zero, unlike f64::max/min.
 * @param {Float64Array | number[]} pixels
 * @param {Float64Array | number[]} _function
 * @param {number} rows
 * @param {number} cols
 * @param {string} config_json
 * @returns {Float64Array}
 */
export function applyIllumination(pixels, _function, rows, cols, config_json) {
    const val4 = +rows;
    const val5 = +cols;
    let ptr0, len0, ptr1, len1, ptr2, len2;
    try {
        ptr0 = passArrayF64ToWasm0(pixels, wasm.__wbindgen_malloc_command_export);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArrayF64ToWasm0(_function, wasm.__wbindgen_malloc_command_export);
        len1 = WASM_VECTOR_LEN;
        ptr2 = passStringToWasm0(config_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
        len2 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr2) { wasm.__wbindgen_free_command_export(ptr2, len2 * 1, 1); }
        if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 8, 8); }
        if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 8, 8); }
        throw e;
    }
    const ret = wasm.applyIllumination(ptr0, len0, ptr1, len1, val4, val5, ptr2, len2);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v6 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free_command_export(ret[0], ret[1] * 8, 8);
    return v6;
}

/**
 * Pool per-field checks, judge each candidate, and recommend. JSON in and out.
 * @param {string} request_json
 * @returns {string}
 */
export function assembleCellComparison(request_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(request_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.assembleCellComparison(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free_command_export(deferred3_0, deferred3_1, 1);
    }
}

/**
 * Automatically screen, tune, and run segmentation pipelines. Pass the
 * pinned ONNX bytes for any pretrained pipeline in the request.
 * @param {string} request_json
 * @param {Uint8Array | number[] | null} [stardist]
 * @param {Uint8Array | number[] | null} [instanseg_fcn]
 * @param {Uint8Array | number[] | null} [instanseg_classifier]
 * @param {Uint8Array | number[] | null} [cellpose]
 * @param {Uint8Array | number[] | null} [splinedist]
 * @param {Uint8Array | number[] | null} [splinedist_phi]
 * @returns {string}
 */
export function autoClassical(request_json, stardist, instanseg_fcn, instanseg_classifier, cellpose, splinedist, splinedist_phi) {
    let deferred9_0;
    let deferred9_1;
    try {
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, ptr6, len6;
        try {
            ptr0 = passStringToWasm0(request_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len0 = WASM_VECTOR_LEN;
            ptr1 = isLikeNone(stardist) ? 0 : passArray8ToWasm0(stardist, wasm.__wbindgen_malloc_command_export);
            len1 = WASM_VECTOR_LEN;
            ptr2 = isLikeNone(instanseg_fcn) ? 0 : passArray8ToWasm0(instanseg_fcn, wasm.__wbindgen_malloc_command_export);
            len2 = WASM_VECTOR_LEN;
            ptr3 = isLikeNone(instanseg_classifier) ? 0 : passArray8ToWasm0(instanseg_classifier, wasm.__wbindgen_malloc_command_export);
            len3 = WASM_VECTOR_LEN;
            ptr4 = isLikeNone(cellpose) ? 0 : passArray8ToWasm0(cellpose, wasm.__wbindgen_malloc_command_export);
            len4 = WASM_VECTOR_LEN;
            ptr5 = isLikeNone(splinedist) ? 0 : passArray8ToWasm0(splinedist, wasm.__wbindgen_malloc_command_export);
            len5 = WASM_VECTOR_LEN;
            ptr6 = isLikeNone(splinedist_phi) ? 0 : passArray8ToWasm0(splinedist_phi, wasm.__wbindgen_malloc_command_export);
            len6 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr6) { wasm.__wbindgen_free_command_export(ptr6, len6 * 1, 1); }
            if (ptr5) { wasm.__wbindgen_free_command_export(ptr5, len5 * 1, 1); }
            if (ptr4) { wasm.__wbindgen_free_command_export(ptr4, len4 * 1, 1); }
            if (ptr3) { wasm.__wbindgen_free_command_export(ptr3, len3 * 1, 1); }
            if (ptr2) { wasm.__wbindgen_free_command_export(ptr2, len2 * 1, 1); }
            if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.autoClassical(ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, ptr6, len6);
        var ptr8 = ret[0];
        var len8 = ret[1];
        if (ret[3]) {
            ptr8 = 0; len8 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred9_0 = ptr8;
        deferred9_1 = len8;
        return getStringFromWasm0(ptr8, len8);
    } finally {
        wasm.__wbindgen_free_command_export(deferred9_0, deferred9_1, 1);
    }
}

/**
 * Calculate one 2D image's illumination function (CellProfiler "Each" mode).
 * Any nonzero mask byte is significant; absent mask preserves has_mask=False.
 * @param {Float64Array | number[]} pixels
 * @param {number} rows
 * @param {number} cols
 * @param {Uint8Array | number[] | null | undefined} mask
 * @param {string} config_json
 * @returns {Float64Array}
 */
export function calculateIllumination(pixels, rows, cols, mask, config_json) {
    const val4 = +rows;
    const val5 = +cols;
    let ptr0, len0, ptr1, len1, ptr2, len2;
    try {
        ptr0 = passArrayF64ToWasm0(pixels, wasm.__wbindgen_malloc_command_export);
        len0 = WASM_VECTOR_LEN;
        ptr1 = isLikeNone(mask) ? 0 : passArray8ToWasm0(mask, wasm.__wbindgen_malloc_command_export);
        len1 = WASM_VECTOR_LEN;
        ptr2 = passStringToWasm0(config_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
        len2 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr2) { wasm.__wbindgen_free_command_export(ptr2, len2 * 1, 1); }
        if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 1, 1); }
        if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 8, 8); }
        throw e;
    }
    const ret = wasm.calculateIllumination(ptr0, len0, val4, val5, ptr1, len1, ptr2, len2);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v6 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free_command_export(ret[0], ret[1] * 8, 8);
    return v6;
}

/**
 * `capabilityLadder(requestJson)`: score a saved classical selection against
 * reference labels after each cumulative policy change.
 * @param {string} request_json
 * @returns {string}
 */
export function capabilityLadder(request_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(request_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.capabilityLadder(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free_command_export(deferred3_0, deferred3_1, 1);
    }
}

/**
 * `cellFieldChecks(cells, nuclei, image, rows, cols, reachPx, spacing)`: the
 * per-cell checks for one field as JSON. Label planes and the finite image are
 * flattened row-major. Missing values are `null`.
 * @param {Uint32Array | number[]} cells
 * @param {Uint32Array | number[]} nuclei
 * @param {Float64Array | number[]} image
 * @param {number} rows
 * @param {number} cols
 * @param {number} reach_px
 * @param {number} spacing
 * @returns {string}
 */
export function cellFieldChecks(cells, nuclei, image, rows, cols, reach_px, spacing) {
    let deferred9_0;
    let deferred9_1;
    try {
        const val4 = +rows;
        const val5 = +cols;
        const val6 = +reach_px;
        const val7 = +spacing;
        let ptr0, len0, ptr1, len1, ptr2, len2;
        try {
            ptr0 = passArray32ToWasm0(cells, wasm.__wbindgen_malloc_command_export);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray32ToWasm0(nuclei, wasm.__wbindgen_malloc_command_export);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArrayF64ToWasm0(image, wasm.__wbindgen_malloc_command_export);
            len2 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr2) { wasm.__wbindgen_free_command_export(ptr2, len2 * 8, 8); }
            if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.cellFieldChecks(ptr0, len0, ptr1, len1, ptr2, len2, val4, val5, val6, val7);
        var ptr8 = ret[0];
        var len8 = ret[1];
        if (ret[3]) {
            ptr8 = 0; len8 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred9_0 = ptr8;
        deferred9_1 = len8;
        return getStringFromWasm0(ptr8, len8);
    } finally {
        wasm.__wbindgen_free_command_export(deferred9_0, deferred9_1, 1);
    }
}

/**
 * `cellReferenceMatches(predicted, reference, rows, cols)`: how each reference
 * cell fared, as JSON.
 * @param {Uint32Array | number[]} predicted
 * @param {Uint32Array | number[]} reference
 * @param {number} rows
 * @param {number} cols
 * @returns {string}
 */
export function cellReferenceMatches(predicted, reference, rows, cols) {
    let deferred6_0;
    let deferred6_1;
    try {
        const val3 = +rows;
        const val4 = +cols;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArray32ToWasm0(predicted, wasm.__wbindgen_malloc_command_export);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray32ToWasm0(reference, wasm.__wbindgen_malloc_command_export);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.cellReferenceMatches(ptr0, len0, ptr1, len1, val3, val4);
        var ptr5 = ret[0];
        var len5 = ret[1];
        if (ret[3]) {
            ptr5 = 0; len5 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred6_0 = ptr5;
        deferred6_1 = len5;
        return getStringFromWasm0(ptr5, len5);
    } finally {
        wasm.__wbindgen_free_command_export(deferred6_0, deferred6_1, 1);
    }
}

/**
 * Segment, check and compare whole-cell candidates. JSON in and out.
 * @param {string} request_json
 * @returns {string}
 */
export function compareCellCandidates(request_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(request_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.compareCellCandidates(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free_command_export(deferred3_0, deferred3_1, 1);
    }
}

/**
 * Translate original `.cppipe` text to an inspectable plan.
 * @param {string} text
 * @returns {string}
 */
export function compile_cppipe(text) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(text, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.compile_cppipe(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free_command_export(deferred3_0, deferred3_1, 1);
    }
}

/**
 * Reconstruct the uint16 samples in C order. Read dimensions with inspectApr.
 * @param {Uint8Array | number[]} data
 * @returns {Uint16Array}
 */
export function decodeApr(data) {
    const ptr0 = passArray8ToWasm0(data, wasm.__wbindgen_malloc_command_export);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.decodeApr(ptr0, len0);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v2 = getArrayU16FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free_command_export(ret[0], ret[1] * 2, 2);
    return v2;
}

/**
 * Encode a plane (Y, X) or volume (Z, Y, X) in C order as CPA-APR bytes.
 * @param {Uint32Array | number[]} shape
 * @param {Uint16Array | number[]} samples
 * @param {number} tolerance
 * @returns {Uint8Array}
 */
export function encodeApr(shape, samples, tolerance) {
    const val3 = +tolerance;
    let ptr0, len0, ptr1, len1;
    try {
        ptr0 = passArray32ToWasm0(shape, wasm.__wbindgen_malloc_command_export);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArray16ToWasm0(samples, wasm.__wbindgen_malloc_command_export);
        len1 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 2, 2); }
        if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 4, 4); }
        throw e;
    }
    const ret = wasm.encodeApr(ptr0, len0, ptr1, len1, val3);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v4 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free_command_export(ret[0], ret[1] * 1, 1);
    return v4;
}

/**
 * Typical object diameter in pixels of a foreground mask (non-zero
 * bytes are foreground): the median equivalent diameter of its
 * 8-connected components, ignoring specks. `undefined` with fewer than
 * three usable components. The same implementation the Python binding's
 * `estimate_object_diameter` and the `size_auto` option use.
 * @param {Uint8Array | number[]} mask
 * @param {number} rows
 * @param {number} cols
 * @returns {number | undefined}
 */
export function estimateObjectDiameter(mask, rows, cols) {
    const val2 = +rows;
    const val3 = +cols;
    const ptr0 = passArray8ToWasm0(mask, wasm.__wbindgen_malloc_command_export);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.estimateObjectDiameter(ptr0, len0, val2, val3);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    return ret[0] === 0 ? undefined : ret[1];
}

/**
 * Segment typed-array pixel input using the real, oracle-verified
 * CellProfiler-compatible `identify_primary_objects` pipeline -- the
 * identical Rust core the Python binding (`cp_anywhere_python`) calls,
 * through the same `build_config`/`ConfigParams` settings surface (see
 * `cp_anywhere::segmentation::ConfigParams` for the full field list; any
 * field omitted from `config_json` uses CellProfiler's own equivalent
 * default, e.g. `threshold_method: "otsu"`). `pixels`/`mask` are plain
 * typed arrays (the bulk numeric data); `config_json` is a JSON object
 * carrying the many optional settings, matching `measureJson`'s own
 * "typed arrays for bulk data, JSON for small/sparse config" split.
 * `evaluateCandidate(pixels, rows, cols, configJson, typical)`: run the
 * native primary-object engine on one candidate and return its score,
 * labels (flat row-major), object count, median diameter in pixels, and
 * hard-constraint failures as JSON.
 * @param {Float64Array | number[]} pixels
 * @param {number} rows
 * @param {number} cols
 * @param {string} config_json
 * @param {number | null} [typical_diameter_px]
 * @returns {string}
 */
export function evaluateCandidate(pixels, rows, cols, config_json, typical_diameter_px) {
    let deferred7_0;
    let deferred7_1;
    try {
        const val3 = +rows;
        const val4 = +cols;
        const val5 = +(isLikeNone(typical_diameter_px) ? 0 : typical_diameter_px);
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArrayF64ToWasm0(pixels, wasm.__wbindgen_malloc_command_export);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(config_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 8, 8); }
            throw e;
        }
        const ret = wasm.evaluateCandidate(ptr0, len0, val3, val4, ptr1, len1, !isLikeNone(typical_diameter_px), val5);
        var ptr6 = ret[0];
        var len6 = ret[1];
        if (ret[3]) {
            ptr6 = 0; len6 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred7_0 = ptr6;
        deferred7_1 = len6;
        return getStringFromWasm0(ptr6, len6);
    } finally {
        wasm.__wbindgen_free_command_export(deferred7_0, deferred7_1, 1);
    }
}

/**
 * Evaluate several threshold candidates in one call without any
 * labeling, declumping, watershed, or filtering -- the cheap pre-filter
 * auto-style consumers need when every full segmentation run differs
 * only in its threshold settings. Matches the Python binding's
 * `evaluate_thresholds`. `configs_json` is a JSON **array** of config
 * objects (each the same shape `identifyPrimaryObjects`'s
 * `config_json` takes; only the threshold-relevant fields are read and
 * missing fields use CellProfiler-equivalent defaults). The result is a
 * JSON array, in the candidates' order, of
 * `{index, threshold, preDeclumpForegroundFraction}` objects.
 * @param {Float64Array | number[]} pixels
 * @param {number} rows
 * @param {number} cols
 * @param {Uint8Array | number[] | null | undefined} mask
 * @param {string} configs_json
 * @returns {any}
 */
export function evaluateThresholds(pixels, rows, cols, mask, configs_json) {
    const val4 = +rows;
    const val5 = +cols;
    let ptr0, len0, ptr1, len1, ptr2, len2;
    try {
        ptr0 = passArrayF64ToWasm0(pixels, wasm.__wbindgen_malloc_command_export);
        len0 = WASM_VECTOR_LEN;
        ptr1 = isLikeNone(mask) ? 0 : passArray8ToWasm0(mask, wasm.__wbindgen_malloc_command_export);
        len1 = WASM_VECTOR_LEN;
        ptr2 = passStringToWasm0(configs_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
        len2 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr2) { wasm.__wbindgen_free_command_export(ptr2, len2 * 1, 1); }
        if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 1, 1); }
        if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 8, 8); }
        throw e;
    }
    const ret = wasm.evaluateThresholds(ptr0, len0, val4, val5, ptr1, len1, ptr2, len2);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}

/**
 * `exportCppipe(configurationJson)`: the seed `.cppipe` text with the
 * selected settings written in.
 * @param {string} configuration_json
 * @returns {string}
 */
export function exportCppipe(configuration_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(configuration_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.exportCppipe(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free_command_export(deferred3_0, deferred3_1, 1);
    }
}

/**
 * `exportObjectCrops(requestJson, pixels, labels)`: crops and exact masks for
 * the requested objects. `pixels` holds each channel's little-endian samples
 * back to back, as bytes; `labels` holds each scope's label plane back to back.
 * The request names the image, size, format (`jpeg`, `png`, `tiff` or `apr`),
 * channels (name and dtype) and scopes (name and object ids). Use `jpeg_quality`
 * for JPEG or `apr_tolerance` for CPA-APR (default 0, lossless).
 * @param {string} request_json
 * @param {Uint8Array | number[]} pixels
 * @param {Uint32Array | number[]} labels
 * @returns {ObjectCropTable}
 */
export function exportObjectCrops(request_json, pixels, labels) {
    let ptr0, len0, ptr1, len1, ptr2, len2;
    try {
        ptr0 = passStringToWasm0(request_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArray8ToWasm0(pixels, wasm.__wbindgen_malloc_command_export);
        len1 = WASM_VECTOR_LEN;
        ptr2 = passArray32ToWasm0(labels, wasm.__wbindgen_malloc_command_export);
        len2 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr2) { wasm.__wbindgen_free_command_export(ptr2, len2 * 4, 4); }
        if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 1, 1); }
        if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 1, 1); }
        throw e;
    }
    const ret = wasm.exportObjectCrops(ptr0, len0, ptr1, len1, ptr2, len2);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return ObjectCropTable.__wrap(ret[0]);
}

/**
 * `foregroundDice(predicted, reference)`: foreground Dice from
 * `cp_anywhere::metrics`.
 * @param {BigUint64Array | bigint[]} predicted
 * @param {BigUint64Array | bigint[]} reference
 * @returns {number}
 */
export function foregroundDice(predicted, reference) {
    let ptr0, len0, ptr1, len1;
    try {
        ptr0 = passArray64ToWasm0(predicted, wasm.__wbindgen_malloc_command_export);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArray64ToWasm0(reference, wasm.__wbindgen_malloc_command_export);
        len1 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 8, 8); }
        if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 8, 8); }
        throw e;
    }
    const ret = wasm.foregroundDice(ptr0, len0, ptr1, len1);
    return ret;
}

/**
 * @param {Float64Array | number[]} pixels
 * @param {number} rows
 * @param {number} cols
 * @param {Uint8Array | number[] | null | undefined} mask
 * @param {string} config_json
 * @returns {SegmentationResult}
 */
export function identifyPrimaryObjects(pixels, rows, cols, mask, config_json) {
    const val4 = +rows;
    const val5 = +cols;
    let ptr0, len0, ptr1, len1, ptr2, len2;
    try {
        ptr0 = passArrayF64ToWasm0(pixels, wasm.__wbindgen_malloc_command_export);
        len0 = WASM_VECTOR_LEN;
        ptr1 = isLikeNone(mask) ? 0 : passArray8ToWasm0(mask, wasm.__wbindgen_malloc_command_export);
        len1 = WASM_VECTOR_LEN;
        ptr2 = passStringToWasm0(config_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
        len2 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr2) { wasm.__wbindgen_free_command_export(ptr2, len2 * 1, 1); }
        if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 1, 1); }
        if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 8, 8); }
        throw e;
    }
    const ret = wasm.identifyPrimaryObjects(ptr0, len0, val4, val5, ptr1, len1, ptr2, len2);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return SegmentationResult.__wrap(ret[0]);
}

/**
 * @param {string} input
 * @returns {SegmentationResult}
 */
export function identifyPrimaryObjectsJson(input) {
    const ptr0 = passStringToWasm0(input, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.identifyPrimaryObjectsJson(ptr0, len0);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return SegmentationResult.__wrap(ret[0]);
}

/**
 * `identifyPrimaryObjects` for 16-bit pixels. Divides every pixel by
 * 65535 first -- exactly what CellProfiler's image loader does for
 * `uint16` images -- so raw camera counts land in the `[0, 1]` range the
 * default `threshold_range` assumes. Rejects `intensity_scale` in the
 * config (it would rescale a second time).
 * @param {Uint16Array | number[]} pixels
 * @param {number} rows
 * @param {number} cols
 * @param {Uint8Array | number[] | null | undefined} mask
 * @param {string} config_json
 * @returns {SegmentationResult}
 */
export function identifyPrimaryObjectsU16(pixels, rows, cols, mask, config_json) {
    const val4 = +rows;
    const val5 = +cols;
    let ptr0, len0, ptr1, len1, ptr2, len2;
    try {
        ptr0 = passArray16ToWasm0(pixels, wasm.__wbindgen_malloc_command_export);
        len0 = WASM_VECTOR_LEN;
        ptr1 = isLikeNone(mask) ? 0 : passArray8ToWasm0(mask, wasm.__wbindgen_malloc_command_export);
        len1 = WASM_VECTOR_LEN;
        ptr2 = passStringToWasm0(config_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
        len2 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr2) { wasm.__wbindgen_free_command_export(ptr2, len2 * 1, 1); }
        if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 1, 1); }
        if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 2, 2); }
        throw e;
    }
    const ret = wasm.identifyPrimaryObjectsU16(ptr0, len0, val4, val5, ptr1, len1, ptr2, len2);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return SegmentationResult.__wrap(ret[0]);
}

/**
 * `identifyPrimaryObjects` for 8-bit pixels; divides by 255 like
 * CellProfiler's image loader. See `identifyPrimaryObjectsU16`.
 * @param {Uint8Array | number[]} pixels
 * @param {number} rows
 * @param {number} cols
 * @param {Uint8Array | number[] | null | undefined} mask
 * @param {string} config_json
 * @returns {SegmentationResult}
 */
export function identifyPrimaryObjectsU8(pixels, rows, cols, mask, config_json) {
    const val4 = +rows;
    const val5 = +cols;
    let ptr0, len0, ptr1, len1, ptr2, len2;
    try {
        ptr0 = passArray8ToWasm0(pixels, wasm.__wbindgen_malloc_command_export);
        len0 = WASM_VECTOR_LEN;
        ptr1 = isLikeNone(mask) ? 0 : passArray8ToWasm0(mask, wasm.__wbindgen_malloc_command_export);
        len1 = WASM_VECTOR_LEN;
        ptr2 = passStringToWasm0(config_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
        len2 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr2) { wasm.__wbindgen_free_command_export(ptr2, len2 * 1, 1); }
        if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 1, 1); }
        if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 1, 1); }
        throw e;
    }
    const ret = wasm.identifyPrimaryObjectsU8(ptr0, len0, val4, val5, ptr1, len1, ptr2, len2);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return SegmentationResult.__wrap(ret[0]);
}

/**
 * Read JSON with the original shape, tolerance, and particle count.
 * @param {Uint8Array | number[]} data
 * @returns {string}
 */
export function inspectApr(data) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passArray8ToWasm0(data, wasm.__wbindgen_malloc_command_export);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.inspectApr(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free_command_export(deferred3_0, deferred3_1, 1);
    }
}

/**
 * `instanceF1(predicted, reference, iouThreshold)`: the one-to-one
 * instance F1 from `cp_anywhere::metrics`, flattened row-major label
 * arrays, inclusive IoU threshold. Empty-vs-empty is 1.
 * @param {BigUint64Array | bigint[]} predicted
 * @param {BigUint64Array | bigint[]} reference
 * @param {number} iou_threshold
 * @returns {number}
 */
export function instanceF1(predicted, reference, iou_threshold) {
    const val3 = +iou_threshold;
    let ptr0, len0, ptr1, len1;
    try {
        ptr0 = passArray64ToWasm0(predicted, wasm.__wbindgen_malloc_command_export);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArray64ToWasm0(reference, wasm.__wbindgen_malloc_command_export);
        len1 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 8, 8); }
        if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 8, 8); }
        throw e;
    }
    const ret = wasm.instanceF1(ptr0, len0, ptr1, len1, val3);
    return ret;
}

/**
 * Original eight-argument typed-array entry point. Keep existing callers
 * working; diagnostic neighbor layers and shape flags use measureWithOptions.
 * @param {Uint32Array | number[]} shape
 * @param {string[]} image_names
 * @param {Float64Array | number[]} images
 * @param {string[]} object_names
 * @param {Uint32Array | number[]} objects
 * @param {Uint8Array | number[] | null | undefined} mask
 * @param {string} image_id
 * @param {string[]} families
 * @returns {string}
 */
export function measure(shape, image_names, images, object_names, objects, mask, image_id, families) {
    let deferred10_0;
    let deferred10_1;
    try {
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, ptr6, len6, ptr7, len7;
        try {
            ptr0 = passArray32ToWasm0(shape, wasm.__wbindgen_malloc_command_export);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayJsValueToWasm0(image_names, wasm.__wbindgen_malloc_command_export);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArrayF64ToWasm0(images, wasm.__wbindgen_malloc_command_export);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passArrayJsValueToWasm0(object_names, wasm.__wbindgen_malloc_command_export);
            len3 = WASM_VECTOR_LEN;
            ptr4 = passArray32ToWasm0(objects, wasm.__wbindgen_malloc_command_export);
            len4 = WASM_VECTOR_LEN;
            ptr5 = isLikeNone(mask) ? 0 : passArray8ToWasm0(mask, wasm.__wbindgen_malloc_command_export);
            len5 = WASM_VECTOR_LEN;
            ptr6 = passStringToWasm0(image_id, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len6 = WASM_VECTOR_LEN;
            ptr7 = passArrayJsValueToWasm0(families, wasm.__wbindgen_malloc_command_export);
            len7 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr7) { wasm.__externref_drop_slice_command_export(ptr7, len7); wasm.__wbindgen_free_command_export(ptr7, len7 * 4, 4); }
            if (ptr6) { wasm.__wbindgen_free_command_export(ptr6, len6 * 1, 1); }
            if (ptr5) { wasm.__wbindgen_free_command_export(ptr5, len5 * 1, 1); }
            if (ptr4) { wasm.__wbindgen_free_command_export(ptr4, len4 * 4, 4); }
            if (ptr3) { wasm.__externref_drop_slice_command_export(ptr3, len3); wasm.__wbindgen_free_command_export(ptr3, len3 * 4, 4); }
            if (ptr2) { wasm.__wbindgen_free_command_export(ptr2, len2 * 8, 8); }
            if (ptr1) { wasm.__externref_drop_slice_command_export(ptr1, len1); wasm.__wbindgen_free_command_export(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.measure(ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, ptr6, len6, ptr7, len7);
        var ptr9 = ret[0];
        var len9 = ret[1];
        if (ret[3]) {
            ptr9 = 0; len9 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred10_0 = ptr9;
        deferred10_1 = len9;
        return getStringFromWasm0(ptr9, len9);
    } finally {
        wasm.__wbindgen_free_command_export(deferred10_0, deferred10_1, 1);
    }
}

/**
 * Run CellProfiler's 2D pairwise colocalization on JSON input -- the
 * same oracle-verified `cp_anywhere::colocalization` core the
 * Python binding (`cp_anywhere_python`) calls. Returns a JSON string
 * `{"image": {"<Correlation_... column name>": <float>, ...},
 * "objects": {"<column name>": [...one per object], ...}}`, matching
 * `cp_anywhere.measure_colocalization`'s own result shape.
 * @param {string} input
 * @returns {string}
 */
export function measureColocalizationJson(input) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(input, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.measureColocalizationJson(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free_command_export(deferred3_0, deferred3_1, 1);
    }
}

/**
 * Run CellProfiler's 2D granularity spectrum on typed-array/JSON input --
 * the same oracle-verified `cp_anywhere::granularity` core the
 * Python binding (`cp_anywhere_python`) calls. Returns a JSON string
 * `{"image": [...], "objects": {"<name>": [[...], ...]}}` (one inner
 * array per scale, ascending 1-based object order), matching
 * `cp_anywhere.measure_granularity`'s own result shape.
 * @param {string} input
 * @returns {string}
 */
export function measureGranularityJson(input) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(input, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.measureGranularityJson(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free_command_export(deferred3_0, deferred3_1, 1);
    }
}

/**
 * Run CellProfiler's 2D radial intensity distribution on typed-array/
 * JSON input -- the same oracle-verified
 * `cp_anywhere::intensity_distribution` core the Python binding
 * (`cp_anywhere_python`) calls. Returns a JSON string
 * `{"<RadialDistribution_... column name>": [...], ...}`, one value per
 * object in ascending 1-based object ID order, matching
 * `cp_anywhere.measure_intensity_distribution`'s own result shape.
 * @param {string} input
 * @returns {string}
 */
export function measureIntensityDistributionJson(input) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(input, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.measureIntensityDistributionJson(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free_command_export(deferred3_0, deferred3_1, 1);
    }
}

/**
 * JSON-string overload kept for small inputs / debugging from plain JS
 * without constructing typed arrays by hand.
 * @param {string} input
 * @returns {string}
 */
export function measureJson(input) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(input, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.measureJson(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free_command_export(deferred3_0, deferred3_1, 1);
    }
}

/**
 * Embed every object of every compartment through the pinned MorphEm
 * ViT-Small graph (the caller passes the pinned ONNX bytes; the package
 * ships no weights). `shape` is the shared grid; `image_names`/`images`
 * and `object_names`/`objects` are flat row-major buffers, one buffer
 * per named channel / compartment, on the camera's 16-bit scale
 * (saturated pixels are exactly 65535). `crop_size` and `seed` match
 * the Python API (`seed` is a 32-bit integer). Returns JSON-encoded
 * `{"image_id": ..., "features": {scope: {column: [values]}},
 * "object_ids": {scope: [ids]}, "feature_names": [...]}` -- the same
 * per-object column shape the Python `MeasurementResult` holds, so the
 * pinned-graph parity already proven in the Rust kernel's fixtures
 * carries straight into the browser.
 * @param {Uint32Array | number[]} shape
 * @param {string[]} image_names
 * @param {Float64Array | number[]} images
 * @param {string[]} object_names
 * @param {Uint32Array | number[]} objects
 * @param {Uint8Array | number[]} model
 * @param {number} crop_size
 * @param {number} seed
 * @param {string} image_id
 * @returns {string}
 */
export function measureMorphem(shape, image_names, images, object_names, objects, model, crop_size, seed, image_id) {
    let deferred11_0;
    let deferred11_1;
    try {
        const val8 = +crop_size;
        const val9 = +seed;
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, ptr6, len6;
        try {
            ptr0 = passArray32ToWasm0(shape, wasm.__wbindgen_malloc_command_export);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayJsValueToWasm0(image_names, wasm.__wbindgen_malloc_command_export);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArrayF64ToWasm0(images, wasm.__wbindgen_malloc_command_export);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passArrayJsValueToWasm0(object_names, wasm.__wbindgen_malloc_command_export);
            len3 = WASM_VECTOR_LEN;
            ptr4 = passArray32ToWasm0(objects, wasm.__wbindgen_malloc_command_export);
            len4 = WASM_VECTOR_LEN;
            ptr5 = passArray8ToWasm0(model, wasm.__wbindgen_malloc_command_export);
            len5 = WASM_VECTOR_LEN;
            ptr6 = passStringToWasm0(image_id, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len6 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr6) { wasm.__wbindgen_free_command_export(ptr6, len6 * 1, 1); }
            if (ptr5) { wasm.__wbindgen_free_command_export(ptr5, len5 * 1, 1); }
            if (ptr4) { wasm.__wbindgen_free_command_export(ptr4, len4 * 4, 4); }
            if (ptr3) { wasm.__externref_drop_slice_command_export(ptr3, len3); wasm.__wbindgen_free_command_export(ptr3, len3 * 4, 4); }
            if (ptr2) { wasm.__wbindgen_free_command_export(ptr2, len2 * 8, 8); }
            if (ptr1) { wasm.__externref_drop_slice_command_export(ptr1, len1); wasm.__wbindgen_free_command_export(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.measureMorphem(ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, val8, val9, ptr6, len6);
        var ptr10 = ret[0];
        var len10 = ret[1];
        if (ret[3]) {
            ptr10 = 0; len10 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred11_0 = ptr10;
        deferred11_1 = len10;
        return getStringFromWasm0(ptr10, len10);
    } finally {
        wasm.__wbindgen_free_command_export(deferred11_0, deferred11_1, 1);
    }
}

/**
 * Embed every object of every compartment through the pinned SAM-Med3D
 * graph (the caller passes the pinned ONNX bytes; the package ships no
 * weights). `shape` is the shared `(planes, rows, cols)` grid;
 * `volume_names`/`volumes` and `object_names`/`objects` are flat
 * plane-major buffers, one buffer per named channel / compartment, on
 * the camera's 16-bit scale. `crop_size` and `seed` match the Python
 * API (`seed` is a 32-bit integer). Returns JSON-encoded
 * `{"image_id": ..., "features": {scope: {column: [values]}},
 * "object_ids": {scope: [ids]}, "feature_names": [...]}` -- the same
 * per-object column shape the Python `MeasurementResult` holds, so the
 * pinned-graph parity already proven in the Rust kernel's fixtures
 * carries straight into the browser.
 * @param {Uint32Array | number[]} shape
 * @param {string[]} volume_names
 * @param {Float64Array | number[]} volumes
 * @param {string[]} object_names
 * @param {Uint32Array | number[]} objects
 * @param {Uint8Array | number[]} model
 * @param {number} crop_size
 * @param {number} seed
 * @param {string} image_id
 * @returns {string}
 */
export function measureSamMed3D(shape, volume_names, volumes, object_names, objects, model, crop_size, seed, image_id) {
    let deferred11_0;
    let deferred11_1;
    try {
        const val8 = +crop_size;
        const val9 = +seed;
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, ptr6, len6;
        try {
            ptr0 = passArray32ToWasm0(shape, wasm.__wbindgen_malloc_command_export);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayJsValueToWasm0(volume_names, wasm.__wbindgen_malloc_command_export);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArrayF64ToWasm0(volumes, wasm.__wbindgen_malloc_command_export);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passArrayJsValueToWasm0(object_names, wasm.__wbindgen_malloc_command_export);
            len3 = WASM_VECTOR_LEN;
            ptr4 = passArray32ToWasm0(objects, wasm.__wbindgen_malloc_command_export);
            len4 = WASM_VECTOR_LEN;
            ptr5 = passArray8ToWasm0(model, wasm.__wbindgen_malloc_command_export);
            len5 = WASM_VECTOR_LEN;
            ptr6 = passStringToWasm0(image_id, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len6 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr6) { wasm.__wbindgen_free_command_export(ptr6, len6 * 1, 1); }
            if (ptr5) { wasm.__wbindgen_free_command_export(ptr5, len5 * 1, 1); }
            if (ptr4) { wasm.__wbindgen_free_command_export(ptr4, len4 * 4, 4); }
            if (ptr3) { wasm.__externref_drop_slice_command_export(ptr3, len3); wasm.__wbindgen_free_command_export(ptr3, len3 * 4, 4); }
            if (ptr2) { wasm.__wbindgen_free_command_export(ptr2, len2 * 8, 8); }
            if (ptr1) { wasm.__externref_drop_slice_command_export(ptr1, len1); wasm.__wbindgen_free_command_export(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.measureSamMed3D(ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, val8, val9, ptr6, len6);
        var ptr10 = ret[0];
        var len10 = ret[1];
        if (ret[3]) {
            ptr10 = 0; len10 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred11_0 = ptr10;
        deferred11_1 = len10;
        return getStringFromWasm0(ptr10, len10);
    } finally {
        wasm.__wbindgen_free_command_export(deferred11_0, deferred11_1, 1);
    }
}

/**
 * Run CellProfiler's 2D Haralick texture measurements on typed-array/
 * JSON input -- the same oracle-verified `cp_anywhere::texture`
 * core the Python binding (`cp_anywhere_python`) calls. Returns a JSON
 * string `{"image": {"<Texture_... column name>": <float>, ...},
 * "objects": {"<column name>": [...one per object], ...}}`, matching
 * `cp_anywhere.measure_texture`'s own result shape.
 * Set `float32: true` when `pixels` contains samples from a float32 plane.
 * @param {string} input
 * @returns {string}
 */
export function measureTextureJson(input) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(input, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.measureTextureJson(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free_command_export(deferred3_0, deferred3_1, 1);
    }
}

/**
 * Measure typed-array inputs and return the reference-compatible JSON
 * structure as a string. `shape`, `images`, `objects`, `mask`, and
 * `families` arrive as real typed arrays / plain JS values through
 * wasm-bindgen; only the (small) output is JSON-encoded, matching the
 * Python `MeasurementResult.to_json()` shape byte-for-byte in meaning.
 * @param {Uint32Array | number[]} shape
 * @param {string[]} image_names
 * @param {Float64Array | number[]} images
 * @param {string[]} object_names
 * @param {Uint32Array | number[]} objects
 * @param {Uint8Array | number[] | null | undefined} mask
 * @param {string} image_id
 * @param {string[]} families
 * @param {string[]} neighbors_scopes
 * @param {string[]} neighbors_expand
 * @param {string[]} full_object_names
 * @param {Uint32Array | number[]} full_objects
 * @param {boolean | null} [size_shape_calculate_zernikes]
 * @param {boolean | null} [size_shape_calculate_advanced]
 * @param {string | null} [neighbors_distances_json]
 * @param {string[] | null} [float32_images]
 * @returns {string}
 */
export function measureWithOptions(shape, image_names, images, object_names, objects, mask, image_id, families, neighbors_scopes, neighbors_expand, full_object_names, full_objects, size_shape_calculate_zernikes, size_shape_calculate_advanced, neighbors_distances_json, float32_images) {
    let deferred16_0;
    let deferred16_1;
    try {
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, ptr6, len6, ptr7, len7, ptr8, len8, ptr9, len9, ptr10, len10, ptr11, len11, ptr12, len12, ptr13, len13;
        try {
            ptr0 = passArray32ToWasm0(shape, wasm.__wbindgen_malloc_command_export);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayJsValueToWasm0(image_names, wasm.__wbindgen_malloc_command_export);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArrayF64ToWasm0(images, wasm.__wbindgen_malloc_command_export);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passArrayJsValueToWasm0(object_names, wasm.__wbindgen_malloc_command_export);
            len3 = WASM_VECTOR_LEN;
            ptr4 = passArray32ToWasm0(objects, wasm.__wbindgen_malloc_command_export);
            len4 = WASM_VECTOR_LEN;
            ptr5 = isLikeNone(mask) ? 0 : passArray8ToWasm0(mask, wasm.__wbindgen_malloc_command_export);
            len5 = WASM_VECTOR_LEN;
            ptr6 = passStringToWasm0(image_id, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len6 = WASM_VECTOR_LEN;
            ptr7 = passArrayJsValueToWasm0(families, wasm.__wbindgen_malloc_command_export);
            len7 = WASM_VECTOR_LEN;
            ptr8 = passArrayJsValueToWasm0(neighbors_scopes, wasm.__wbindgen_malloc_command_export);
            len8 = WASM_VECTOR_LEN;
            ptr9 = passArrayJsValueToWasm0(neighbors_expand, wasm.__wbindgen_malloc_command_export);
            len9 = WASM_VECTOR_LEN;
            ptr10 = passArrayJsValueToWasm0(full_object_names, wasm.__wbindgen_malloc_command_export);
            len10 = WASM_VECTOR_LEN;
            ptr11 = passArray32ToWasm0(full_objects, wasm.__wbindgen_malloc_command_export);
            len11 = WASM_VECTOR_LEN;
            ptr12 = isLikeNone(neighbors_distances_json) ? 0 : passStringToWasm0(neighbors_distances_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len12 = WASM_VECTOR_LEN;
            ptr13 = isLikeNone(float32_images) ? 0 : passArrayJsValueToWasm0(float32_images, wasm.__wbindgen_malloc_command_export);
            len13 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr13) { wasm.__externref_drop_slice_command_export(ptr13, len13); wasm.__wbindgen_free_command_export(ptr13, len13 * 4, 4); }
            if (ptr12) { wasm.__wbindgen_free_command_export(ptr12, len12 * 1, 1); }
            if (ptr11) { wasm.__wbindgen_free_command_export(ptr11, len11 * 4, 4); }
            if (ptr10) { wasm.__externref_drop_slice_command_export(ptr10, len10); wasm.__wbindgen_free_command_export(ptr10, len10 * 4, 4); }
            if (ptr9) { wasm.__externref_drop_slice_command_export(ptr9, len9); wasm.__wbindgen_free_command_export(ptr9, len9 * 4, 4); }
            if (ptr8) { wasm.__externref_drop_slice_command_export(ptr8, len8); wasm.__wbindgen_free_command_export(ptr8, len8 * 4, 4); }
            if (ptr7) { wasm.__externref_drop_slice_command_export(ptr7, len7); wasm.__wbindgen_free_command_export(ptr7, len7 * 4, 4); }
            if (ptr6) { wasm.__wbindgen_free_command_export(ptr6, len6 * 1, 1); }
            if (ptr5) { wasm.__wbindgen_free_command_export(ptr5, len5 * 1, 1); }
            if (ptr4) { wasm.__wbindgen_free_command_export(ptr4, len4 * 4, 4); }
            if (ptr3) { wasm.__externref_drop_slice_command_export(ptr3, len3); wasm.__wbindgen_free_command_export(ptr3, len3 * 4, 4); }
            if (ptr2) { wasm.__wbindgen_free_command_export(ptr2, len2 * 8, 8); }
            if (ptr1) { wasm.__externref_drop_slice_command_export(ptr1, len1); wasm.__wbindgen_free_command_export(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.measureWithOptions(ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, ptr6, len6, ptr7, len7, ptr8, len8, ptr9, len9, ptr10, len10, ptr11, len11, isLikeNone(size_shape_calculate_zernikes) ? 0xFFFFFF : size_shape_calculate_zernikes ? 1 : 0, isLikeNone(size_shape_calculate_advanced) ? 0xFFFFFF : size_shape_calculate_advanced ? 1 : 0, ptr12, len12, ptr13, len13);
        var ptr15 = ret[0];
        var len15 = ret[1];
        if (ret[3]) {
            ptr15 = 0; len15 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred16_0 = ptr15;
        deferred16_1 = len15;
        return getStringFromWasm0(ptr15, len15);
    } finally {
        wasm.__wbindgen_free_command_export(deferred16_0, deferred16_1, 1);
    }
}

/**
 * `newReview(mode, status)`: the `review.json` text for a fresh record.
 * @param {string} mode
 * @param {string} status
 * @returns {string}
 */
export function newReview(mode, status) {
    let deferred4_0;
    let deferred4_1;
    try {
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(mode, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(status, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.newReview(ptr0, len0, ptr1, len1);
        var ptr3 = ret[0];
        var len3 = ret[1];
        if (ret[3]) {
            ptr3 = 0; len3 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred4_0 = ptr3;
        deferred4_1 = len3;
        return getStringFromWasm0(ptr3, len3);
    } finally {
        wasm.__wbindgen_free_command_export(deferred4_0, deferred4_1, 1);
    }
}

/**
 * Map channel roles onto targets, run AutoSegment, and record the plan.
 * Pass the package version and the UTC record time in the request.
 * @param {string} request_json
 * @param {Uint8Array | number[] | null} [stardist]
 * @param {Uint8Array | number[] | null} [instanseg_fcn]
 * @param {Uint8Array | number[] | null} [instanseg_classifier]
 * @param {Uint8Array | number[] | null} [cellpose]
 * @param {Uint8Array | number[] | null} [splinedist]
 * @param {Uint8Array | number[] | null} [splinedist_phi]
 * @returns {string}
 */
export function planClassical(request_json, stardist, instanseg_fcn, instanseg_classifier, cellpose, splinedist, splinedist_phi) {
    let deferred9_0;
    let deferred9_1;
    try {
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, ptr6, len6;
        try {
            ptr0 = passStringToWasm0(request_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len0 = WASM_VECTOR_LEN;
            ptr1 = isLikeNone(stardist) ? 0 : passArray8ToWasm0(stardist, wasm.__wbindgen_malloc_command_export);
            len1 = WASM_VECTOR_LEN;
            ptr2 = isLikeNone(instanseg_fcn) ? 0 : passArray8ToWasm0(instanseg_fcn, wasm.__wbindgen_malloc_command_export);
            len2 = WASM_VECTOR_LEN;
            ptr3 = isLikeNone(instanseg_classifier) ? 0 : passArray8ToWasm0(instanseg_classifier, wasm.__wbindgen_malloc_command_export);
            len3 = WASM_VECTOR_LEN;
            ptr4 = isLikeNone(cellpose) ? 0 : passArray8ToWasm0(cellpose, wasm.__wbindgen_malloc_command_export);
            len4 = WASM_VECTOR_LEN;
            ptr5 = isLikeNone(splinedist) ? 0 : passArray8ToWasm0(splinedist, wasm.__wbindgen_malloc_command_export);
            len5 = WASM_VECTOR_LEN;
            ptr6 = isLikeNone(splinedist_phi) ? 0 : passArray8ToWasm0(splinedist_phi, wasm.__wbindgen_malloc_command_export);
            len6 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr6) { wasm.__wbindgen_free_command_export(ptr6, len6 * 1, 1); }
            if (ptr5) { wasm.__wbindgen_free_command_export(ptr5, len5 * 1, 1); }
            if (ptr4) { wasm.__wbindgen_free_command_export(ptr4, len4 * 1, 1); }
            if (ptr3) { wasm.__wbindgen_free_command_export(ptr3, len3 * 1, 1); }
            if (ptr2) { wasm.__wbindgen_free_command_export(ptr2, len2 * 1, 1); }
            if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.planClassical(ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, ptr6, len6);
        var ptr8 = ret[0];
        var len8 = ret[1];
        if (ret[3]) {
            ptr8 = 0; len8 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred9_0 = ptr8;
        deferred9_1 = len8;
        return getStringFromWasm0(ptr8, len8);
    } finally {
        wasm.__wbindgen_free_command_export(deferred9_0, deferred9_1, 1);
    }
}

/**
 * `projectFeatures(data, columns, method, nNeighbors, minDist, nEpochs, seed)`
 * places the rows of a row-major table on a plane. `method` is `"umap"` or
 * `"pca"`; `nEpochs` of 0 picks the default.
 * @param {Float64Array | number[]} data
 * @param {number} columns
 * @param {string} method
 * @param {number} n_neighbors
 * @param {number} min_dist
 * @param {number} n_epochs
 * @param {number} seed
 * @returns {FeatureProjection}
 */
export function projectFeatures(data, columns, method, n_neighbors, min_dist, n_epochs, seed) {
    const val3 = +columns;
    const val4 = +n_neighbors;
    const val5 = +min_dist;
    const val6 = +n_epochs;
    const val7 = +seed;
    let ptr0, len0, ptr1, len1;
    try {
        ptr0 = passArrayF64ToWasm0(data, wasm.__wbindgen_malloc_command_export);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passStringToWasm0(method, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
        len1 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 1, 1); }
        if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 8, 8); }
        throw e;
    }
    const ret = wasm.projectFeatures(ptr0, len0, val3, ptr1, len1, val4, val5, val6, val7);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return FeatureProjection.__wrap(ret[0]);
}

/**
 * `rankFeatures(data, columns, coordinates)` ranks the table's columns by how
 * well each tracks the two coordinate axes, best first.
 * @param {Float64Array | number[]} data
 * @param {number} columns
 * @param {Float64Array | number[]} coordinates
 * @returns {Uint32Array}
 */
export function rankFeatures(data, columns, coordinates) {
    const val3 = +columns;
    let ptr0, len0, ptr1, len1;
    try {
        ptr0 = passArrayF64ToWasm0(data, wasm.__wbindgen_malloc_command_export);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArrayF64ToWasm0(coordinates, wasm.__wbindgen_malloc_command_export);
        len1 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 8, 8); }
        if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 8, 8); }
        throw e;
    }
    const ret = wasm.rankFeatures(ptr0, len0, val3, ptr1, len1);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v4 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free_command_export(ret[0], ret[1] * 4, 4);
    return v4;
}

/**
 * `renderReport(evidenceJson, reviewJson)`: the self-contained HTML report.
 * @param {string} evidence_json
 * @param {string} review_json
 * @returns {string}
 */
export function renderReport(evidence_json, review_json) {
    let deferred4_0;
    let deferred4_1;
    try {
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(evidence_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(review_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.renderReport(ptr0, len0, ptr1, len1);
        var ptr3 = ret[0];
        var len3 = ret[1];
        if (ret[3]) {
            ptr3 = 0; len3 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred4_0 = ptr3;
        deferred4_1 = len3;
        return getStringFromWasm0(ptr3, len3);
    } finally {
        wasm.__wbindgen_free_command_export(deferred4_0, deferred4_1, 1);
    }
}

/**
 * `reviewApply(reviewJson, opJson)`: apply one decision, return the new
 * `review.json` text. The op carries its own `timestamp`.
 * @param {string} review_json
 * @param {string} op_json
 * @returns {string}
 */
export function reviewApply(review_json, op_json) {
    let deferred4_0;
    let deferred4_1;
    try {
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(review_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(op_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.reviewApply(ptr0, len0, ptr1, len1);
        var ptr3 = ret[0];
        var len3 = ret[1];
        if (ret[3]) {
            ptr3 = 0; len3 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred4_0 = ptr3;
        deferred4_1 = len3;
        return getStringFromWasm0(ptr3, len3);
    } finally {
        wasm.__wbindgen_free_command_export(deferred4_0, deferred4_1, 1);
    }
}

/**
 * Run original `.cppipe` text over named, decoded row-major planes.
 * `images_json` describes the name, shape, dtype, and optional role of each plane.
 * Use `image` (default), `objects` (retained), or `object_diagnostics` (small-removed).
 * Only images accept scaling. `pixels` concatenates the planes in descriptor order.
 * @param {string} text
 * @param {string} images_json
 * @param {Float64Array | number[]} pixels
 * @returns {string}
 */
export function run_cppipe(text, images_json, pixels) {
    let deferred5_0;
    let deferred5_1;
    try {
        let ptr0, len0, ptr1, len1, ptr2, len2;
        try {
            ptr0 = passStringToWasm0(text, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(images_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArrayF64ToWasm0(pixels, wasm.__wbindgen_malloc_command_export);
            len2 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr2) { wasm.__wbindgen_free_command_export(ptr2, len2 * 8, 8); }
            if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.run_cppipe(ptr0, len0, ptr1, len1, ptr2, len2);
        var ptr4 = ret[0];
        var len4 = ret[1];
        if (ret[3]) {
            ptr4 = 0; len4 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred5_0 = ptr4;
        deferred5_1 = len4;
        return getStringFromWasm0(ptr4, len4);
    } finally {
        wasm.__wbindgen_free_command_export(deferred5_0, deferred5_1, 1);
    }
}

/**
 * Like [`run_cppipe`], with per-field options as a JSON object:
 * `{"rules": {"rules.txt": "<rules file text>"}, "last_image_set": true}`.
 * The browser has no filesystem, so FlagImage rules are passed as text keyed
 * by the rules file name. `last_image_set` marks the final set of a group for
 * FlagImage's "Ignore flag skips on last cycle?". Both keys are optional.
 * @param {string} text
 * @param {string} images_json
 * @param {Float64Array | number[]} pixels
 * @param {string} options_json
 * @returns {string}
 */
export function run_cppipe_with_options(text, images_json, pixels, options_json) {
    let deferred6_0;
    let deferred6_1;
    try {
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3;
        try {
            ptr0 = passStringToWasm0(text, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(images_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArrayF64ToWasm0(pixels, wasm.__wbindgen_malloc_command_export);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passStringToWasm0(options_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len3 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr3) { wasm.__wbindgen_free_command_export(ptr3, len3 * 1, 1); }
            if (ptr2) { wasm.__wbindgen_free_command_export(ptr2, len2 * 8, 8); }
            if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.run_cppipe_with_options(ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3);
        var ptr5 = ret[0];
        var len5 = ret[1];
        if (ret[3]) {
            ptr5 = 0; len5 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred6_0 = ptr5;
        deferred6_1 = len5;
        return getStringFromWasm0(ptr5, len5);
    } finally {
        wasm.__wbindgen_free_command_export(deferred6_0, deferred6_1, 1);
    }
}

/**
 * Sample named numeric ranges and categorical lists using an integer seed
 * supplied as its unsigned little-endian 32-bit words.
 * @param {string} space_json
 * @param {Uint32Array | number[]} seed_words
 * @returns {string}
 */
export function sampleAutoSegmentParameters(space_json, seed_words) {
    let deferred4_0;
    let deferred4_1;
    try {
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(space_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray32ToWasm0(seed_words, wasm.__wbindgen_malloc_command_export);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.sampleAutoSegmentParameters(ptr0, len0, ptr1, len1);
        var ptr3 = ret[0];
        var len3 = ret[1];
        if (ret[3]) {
            ptr3 = 0; len3 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred4_0 = ptr3;
        deferred4_1 = len3;
        return getStringFromWasm0(ptr3, len3);
    } finally {
        wasm.__wbindgen_free_command_export(deferred4_0, deferred4_1, 1);
    }
}

/**
 * Select explicit classical nuclei and cell settings from a JSON request.
 * @param {string} request_json
 * @returns {string}
 */
export function searchClassical(request_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(request_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.searchClassical(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free_command_export(deferred3_0, deferred3_1, 1);
    }
}

/**
 * Label face-connected particles at or above a uint16 threshold.
 * @param {Uint8Array | number[]} data
 * @param {number} threshold
 * @returns {Uint32Array}
 */
export function segmentApr(data, threshold) {
    const val2 = +threshold;
    const ptr0 = passArray8ToWasm0(data, wasm.__wbindgen_malloc_command_export);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.segmentApr(ptr0, len0, val2);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v3 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free_command_export(ret[0], ret[1] * 4, 4);
    return v3;
}

/**
 * `segmentationConfigJson(payloadJson)`: the `segmentation-config.json` text.
 * @param {string} payload_json
 * @returns {string}
 */
export function segmentationConfigJson(payload_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(payload_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.segmentationConfigJson(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free_command_export(deferred3_0, deferred3_1, 1);
    }
}

/**
 * `segmentationConfigJsonFor(payloadJson, configurationJson)`: as
 * `segmentationConfigJson`, with `cppipe_settings` taken from the saved
 * configuration (pass `"null"` when nothing was selected).
 * @param {string} payload_json
 * @param {string} configuration_json
 * @returns {string}
 */
export function segmentationConfigJsonFor(payload_json, configuration_json) {
    let deferred4_0;
    let deferred4_1;
    try {
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(payload_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(configuration_json, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free_command_export(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.segmentationConfigJsonFor(ptr0, len0, ptr1, len1);
        var ptr3 = ret[0];
        var len3 = ret[1];
        if (ret[3]) {
            ptr3 = 0; len3 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred4_0 = ptr3;
        deferred4_1 = len3;
        return getStringFromWasm0(ptr3, len3);
    } finally {
        wasm.__wbindgen_free_command_export(deferred4_0, deferred4_1, 1);
    }
}

/**
 * Return experiment threshold Mean, Median and Std as JSON with the exact
 * CellProfiler column names. Concatenate each named column's threshold series
 * in `values`, in `column_names` order, with one entry in `column_lengths` per
 * series. Nonfinite inputs are ignored. An all-nonfinite or empty series yields
 * `{"nonfinite":"NaN"}` for each statistic.
 * @param {string[]} column_names
 * @param {Uint32Array | number[]} column_lengths
 * @param {Float64Array | number[]} values
 * @returns {string}
 */
export function summarizeImageQualityThresholds(column_names, column_lengths, values) {
    let deferred5_0;
    let deferred5_1;
    try {
        let ptr0, len0, ptr1, len1, ptr2, len2;
        try {
            ptr0 = passArrayJsValueToWasm0(column_names, wasm.__wbindgen_malloc_command_export);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray32ToWasm0(column_lengths, wasm.__wbindgen_malloc_command_export);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArrayF64ToWasm0(values, wasm.__wbindgen_malloc_command_export);
            len2 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr2) { wasm.__wbindgen_free_command_export(ptr2, len2 * 8, 8); }
            if (ptr1) { wasm.__wbindgen_free_command_export(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__externref_drop_slice_command_export(ptr0, len0); wasm.__wbindgen_free_command_export(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.summarizeImageQualityThresholds(ptr0, len0, ptr1, len1, ptr2, len2);
        var ptr4 = ret[0];
        var len4 = ret[1];
        if (ret[3]) {
            ptr4 = 0; len4 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred5_0 = ptr4;
        deferred5_1 = len4;
        return getStringFromWasm0(ptr4, len4);
    } finally {
        wasm.__wbindgen_free_command_export(deferred5_0, deferred5_1, 1);
    }
}
function __wbg_get_imports() {
    const import0 = {
        __proto__: null,
        __wbg___wbindgen_string_get_7ce8eee7fd327545: function(arg0, arg1) {
            const obj = arg1;
            const ret = typeof(obj) === 'string' ? obj : undefined;
            var ptr1 = isLikeNone(ret) ? 0 : passStringToWasm0(ret, wasm.__wbindgen_malloc_command_export, wasm.__wbindgen_realloc_command_export);
            var len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg___wbindgen_throw_4c88d8bf264fd984: function(arg0, arg1) {
            throw new Error(getStringFromWasm0(arg0, arg1));
        },
        __wbg_getRandomValues_8b6f1f663e6f188d: function() { return handleError(function (arg0, arg1) {
            globalThis.crypto.getRandomValues(getArrayU8FromWasm0(arg0, arg1));
        }, arguments); },
        __wbg_now_2fdd3ebee1323784: function() {
            const ret = performance.now();
            return ret;
        },
        __wbindgen_generic_0000000000000001: function(arg0, arg1) {
            // Cast intrinsic for `Ref(String) -> Externref`.
            const ret = getStringFromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            table.set(0, undefined);
            table.set(1024, undefined);
            table.set(1025, null);
            table.set(1026, true);
            table.set(1027, false);
        },
    };
    return {
        __proto__: null,
        "./cp_anywhere_bg.js": import0,
    };
}

const CppipePipelineFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_cppipepipeline_free(ptr, 1));
const FeatureProjectionFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_featureprojection_free(ptr, 1));
const ModelRegistryFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_modelregistry_free(ptr, 1));
const ModelSegmentationFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_modelsegmentation_free(ptr, 1));
const ObjectCropTableFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_objectcroptable_free(ptr, 1));
const SegmentationResultFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_segmentationresult_free(ptr, 1));

function addToExternrefTable0(obj) {
    const idx = wasm.__externref_table_alloc_command_export();
    wasm.__wbindgen_externrefs.set(idx, obj);
    return idx;
}

function getArrayF64FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat64ArrayMemory0().subarray(ptr / 8, ptr / 8 + len);
}

function getArrayU16FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint16ArrayMemory0().subarray(ptr / 2, ptr / 2 + len);
}

function getArrayU32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayU8FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint8ArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
}

let cachedBigUint64ArrayMemory0 = null;
function getBigUint64ArrayMemory0() {
    if (cachedBigUint64ArrayMemory0 === null || cachedBigUint64ArrayMemory0.byteLength === 0) {
        cachedBigUint64ArrayMemory0 = new BigUint64Array(wasm.memory.buffer);
    }
    return cachedBigUint64ArrayMemory0;
}

let cachedDataViewMemory0 = null;
function getDataViewMemory0() {
    if (cachedDataViewMemory0 === null || cachedDataViewMemory0.buffer.detached === true || (cachedDataViewMemory0.buffer.detached === undefined && cachedDataViewMemory0.buffer !== wasm.memory.buffer)) {
        cachedDataViewMemory0 = new DataView(wasm.memory.buffer);
    }
    return cachedDataViewMemory0;
}

let cachedFloat32ArrayMemory0 = null;
function getFloat32ArrayMemory0() {
    if (cachedFloat32ArrayMemory0 === null || cachedFloat32ArrayMemory0.byteLength === 0) {
        cachedFloat32ArrayMemory0 = new Float32Array(wasm.memory.buffer);
    }
    return cachedFloat32ArrayMemory0;
}

let cachedFloat64ArrayMemory0 = null;
function getFloat64ArrayMemory0() {
    if (cachedFloat64ArrayMemory0 === null || cachedFloat64ArrayMemory0.byteLength === 0) {
        cachedFloat64ArrayMemory0 = new Float64Array(wasm.memory.buffer);
    }
    return cachedFloat64ArrayMemory0;
}

function getStringFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return decodeText(getUint8ArrayMemory0().subarray(ptr, ptr + len));
}

let cachedUint16ArrayMemory0 = null;
function getUint16ArrayMemory0() {
    if (cachedUint16ArrayMemory0 === null || cachedUint16ArrayMemory0.byteLength === 0) {
        cachedUint16ArrayMemory0 = new Uint16Array(wasm.memory.buffer);
    }
    return cachedUint16ArrayMemory0;
}

let cachedUint32ArrayMemory0 = null;
function getUint32ArrayMemory0() {
    if (cachedUint32ArrayMemory0 === null || cachedUint32ArrayMemory0.byteLength === 0) {
        cachedUint32ArrayMemory0 = new Uint32Array(wasm.memory.buffer);
    }
    return cachedUint32ArrayMemory0;
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

function handleError(f, args) {
    try {
        return f.apply(this, args);
    } catch (e) {
        const idx = addToExternrefTable0(e);
        wasm.__wbindgen_exn_store_command_export(idx);
    }
}

function isLikeNone(x) {
    return x === undefined || x === null;
}

function passArray16ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 2, 2) >>> 0;
    getUint16ArrayMemory0().set(arg, ptr / 2);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArray32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getUint32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArray64ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 8, 8) >>> 0;
    getBigUint64ArrayMemory0().set(arg, ptr / 8);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArray8ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 1, 1) >>> 0;
    getUint8ArrayMemory0().set(arg, ptr / 1);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArrayF32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getFloat32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArrayF64ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 8, 8) >>> 0;
    getFloat64ArrayMemory0().set(arg, ptr / 8);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArrayJsValueToWasm0(array, malloc) {
    const ptr = malloc(array.length * 4, 4) >>> 0;
    for (let i = 0; i < array.length; i++) {
        const add = addToExternrefTable0(array[i]);
        getDataViewMemory0().setUint32(ptr + 4 * i, add, true);
    }
    WASM_VECTOR_LEN = array.length;
    return ptr;
}

function passStringToWasm0(arg, malloc, realloc) {
    if (realloc === undefined) {
        const buf = cachedTextEncoder.encode(arg);
        const ptr = malloc(buf.length, 1) >>> 0;
        getUint8ArrayMemory0().subarray(ptr, ptr + buf.length).set(buf);
        WASM_VECTOR_LEN = buf.length;
        return ptr;
    }

    let len = arg.length;
    let ptr = malloc(len, 1) >>> 0;

    const mem = getUint8ArrayMemory0();

    let offset = 0;

    for (; offset < len; offset++) {
        const code = arg.charCodeAt(offset);
        if (code > 0x7F) break;
        mem[ptr + offset] = code;
    }
    if (offset !== len) {
        if (offset !== 0) {
            arg = arg.slice(offset);
        }
        ptr = realloc(ptr, len, len = offset + arg.length * 3, 1) >>> 0;
        const view = getUint8ArrayMemory0().subarray(ptr + offset, ptr + len);
        const ret = cachedTextEncoder.encodeInto(arg, view);

        offset += ret.written;
        ptr = realloc(ptr, len, offset, 1) >>> 0;
    }

    WASM_VECTOR_LEN = offset;
    return ptr;
}

function takeFromExternrefTable0(idx) {
    const value = wasm.__wbindgen_externrefs.get(idx);
    wasm.__externref_table_dealloc_command_export(idx);
    return value;
}

let cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
cachedTextDecoder.decode();
const MAX_SAFARI_DECODE_BYTES = 2146435072;
let numBytesDecoded = 0;
function decodeText(bytes) {
    numBytesDecoded += bytes.length;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
        cachedTextDecoder.decode();
        numBytesDecoded = bytes.length;
    }
    return cachedTextDecoder.decode(bytes);
}

const cachedTextEncoder = new TextEncoder();

if (!('encodeInto' in cachedTextEncoder)) {
    cachedTextEncoder.encodeInto = function (arg, view) {
        const buf = cachedTextEncoder.encode(arg);
        view.set(buf);
        return {
            read: arg.length,
            written: buf.length
        };
    };
}

let WASM_VECTOR_LEN = 0;

let wasmModule, wasmInstance, wasm;
function __wbg_finalize_init(instance, module) {
    wasmInstance = instance;
    wasm = instance.exports;
    wasmModule = module;
    cachedBigUint64ArrayMemory0 = null;
    cachedDataViewMemory0 = null;
    cachedFloat32ArrayMemory0 = null;
    cachedFloat64ArrayMemory0 = null;
    cachedUint16ArrayMemory0 = null;
    cachedUint32ArrayMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    wasm.__wbindgen_start();
    return wasm;
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (!module.ok) {
            throw new Error(`failed to fetch Wasm: ${module.status} ${module.statusText} fetching '${module.url}'`);
        }

        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);
            } catch (e) {
                const validResponse = expectedResponseType(module.type);

                if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else { throw e; }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);
    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };
        } else {
            return instance;
        }
    }

    function expectedResponseType(type) {
        switch (type) {
            case 'basic': case 'cors': case 'default': return true;
        }
        return false;
    }
}

function initSync(module) {
    if (wasm !== undefined) return wasm;


    if (module !== undefined) {
        if (Object.getPrototypeOf(module) === Object.prototype) {
            ({module} = module)
        } else {
            console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
        }
    }

    const imports = __wbg_get_imports();
    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance, module);
}

let __wbg_init_promise;
async function __wbg_init(module_or_path) {
    if (wasm !== undefined) return wasm;
    if (__wbg_init_promise === undefined) {
        __wbg_init_promise = __wbg_init_once(module_or_path);
        __wbg_init_promise.catch(() => { __wbg_init_promise = undefined; });
    }
    return __wbg_init_promise;
}

async function __wbg_init_once(module_or_path) {

    if (module_or_path !== undefined) {
        if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
            ({module_or_path} = module_or_path)
        } else {
            console.warn('using deprecated parameters for the initialization function; pass a single object instead')
        }
    }

    if (module_or_path === undefined) {
        module_or_path = new URL('cp_anywhere_bg.wasm', import.meta.url);
    }
    const imports = __wbg_get_imports();

    if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
        module_or_path = fetch(module_or_path);
    }

    const { instance, module } = await __wbg_load(await module_or_path, imports);

    return __wbg_finalize_init(instance, module);
}

export { initSync, __wbg_init as default };
