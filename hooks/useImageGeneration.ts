import React, { useState, useCallback, useRef } from 'react';
import { GoogleGenAI } from "@google/genai";
import { ProjectState, Scene, AgentStatus } from '../types';

import {
    GLOBAL_STYLES, CAMERA_MODELS, LENS_OPTIONS, CAMERA_ANGLES,
    DEFAULT_META_TOKENS, TRANSITION_TYPES
} from '../constants/presets';
import { DIRECTOR_PRESETS, DirectorCategory } from '../constants/directors';
import { getPresetById } from '../utils/scriptPresets';
import { uploadImageToSupabase, syncUserStatsToCloud } from '../utils/storageUtils';
import { safeGetImageData, callGeminiVisionReasoning, preWarmImageCache, fixMimeType, base64ToBlobUrl } from '../utils/geminiUtils';
import { GommoAI, urlToBase64 } from '../utils/gommoAI';
import { IMAGE_MODELS } from '../utils/appConstants';
import {
    isImperialUltraEnabled,
    checkImperialHealth,
    callImperialImage,
    getImperialKeySource,
    getImageFallbackChain,
} from '../utils/imperialUltraClient';
import { normalizePrompt, normalizePromptAsync, formatNormalizationLog, needsNormalization, containsVietnamese } from '../utils/promptNormalizer';
import { recordPrompt, approvePrompt, getSuggestedKeywords } from '../utils/dopLearning';
import { analyzeSceneContinuity, extractCharacterState } from '../utils/dopIntelligence';
import { incrementGlobalStats, recordGeneratedImage } from '../utils/userGlobalStats';
import { validateRaccord as validateRaccordWithVision, formatValidationResult } from '../utils/dopRaccordValidator';
import type { RaccordValidationResult } from '../utils/dopRaccordValidator';
import { isGridModel, splitImageGrid } from '../utils/imageUtils';
import { RetryContext, getCorrectionPrompt } from '../utils/dopCorrections';
import { loadDirectorMemory, saveDirectorMemory, recordGeneration as recordDirectorGeneration } from '../utils/directorBrain';
// Helper function to clean VEO-specific tokens from prompt for image generation
const cleanPromptForImageGen = (prompt: string): string => {
    return prompt
        .replace(/\[\d{2}:\d{2}-\d{2}:\d{2}\]/g, '') // Remove timestamps [00:00-00:05]
        .replace(/SFX:.*?(\.|$)/gi, '') // Remove SFX descriptions
        .replace(/Emotion:.*?(\.|$)/gi, '') // Remove Emotion descriptions
        .replace(/\s+/g, ' ') // Collapse whitespace
        .trim();
};

// Helper: Determine which provider to use based on model ID
const getProviderFromModel = (modelId: string): 'gemini' | 'gommo' | 'imperial' => {
    const model = IMAGE_MODELS.find(m => m.value === modelId);
    // Force 'imperial' for vertex-key.com model prefixes
    const vertexPrefixes = ['gem/', 'imy/', 'ima/', 'imi/', 'imr/', 'imp/'];
    if (vertexPrefixes.some(p => modelId.startsWith(p)) || modelId.startsWith('gemini-image-') || modelId === 'gemini-2.5-flash-image') {
        return 'imperial';
    }
    return (model?.provider as 'gemini' | 'gommo' | 'imperial') || 'gemini';
};

// Helper: Delay function for retries
const delay = (ms: number) => new Promise(resolve => setTimeout(resolve, ms));

// Helper: Retry wrapper for transient API errors (500, 503, 429)
// Does NOT retry policy violations - content issues won't be fixed by retry
const withRetry = async <T>(
    fn: () => Promise<T>,
    operationName: string,
    maxRetries: number = 3
): Promise<T> => {
    let lastError: Error | null = null;

    for (let attempt = 1; attempt <= maxRetries; attempt++) {
        try {
            return await fn();
        } catch (error: any) {
            lastError = error;
            const errorMessage = String(error?.message || error).toLowerCase();

            // Check for POLICY VIOLATIONS - these should NOT be retried
            const isPolicyViolation =
                errorMessage.includes('policy') ||
                errorMessage.includes('safety') ||
                errorMessage.includes('blocked') ||
                errorMessage.includes('harmful') ||
                errorMessage.includes('inappropriate') ||
                errorMessage.includes('prohibited') ||
                errorMessage.includes('violation') ||
                errorMessage.includes('content filter') ||
                errorMessage.includes('nsfw') ||
                errorMessage.includes('sexual') ||
                errorMessage.includes('violence') ||
                errorMessage.includes('hate speech') ||
                errorMessage.includes('dangerous');

            if (isPolicyViolation) {
                console.log(`[${operationName}] ❌ Policy violation detected - NOT retrying:`, errorMessage.substring(0, 100));
                throw error;
            }

            // Check if it's a retryable transient error
            const isRetryable =
                errorMessage.includes('500') ||
                errorMessage.includes('503') ||
                errorMessage.includes('429') ||
                errorMessage.includes('overloaded') ||
                errorMessage.includes('unavailable') ||
                errorMessage.includes('internal') ||
                errorMessage.includes('resource_exhausted');

            if (!isRetryable || attempt === maxRetries) {
                throw error;
            }

            // Exponential backoff: 2s, 4s, 8s
            const waitTime = Math.pow(2, attempt) * 1000;
            console.log(`[${operationName}] ⚠️ Attempt ${attempt}/${maxRetries} failed (transient). Retrying in ${waitTime / 1000}s...`);
            await delay(waitTime);
        }
    }

    throw lastError;
};

// Helper: Create inline data object with sanitized MIME type
// This prevents "Unsupported MIME type: application/octet-stream" errors
const createInlineData = (data: string, mimeType: string, sourceUrl?: string) => {
    return {
        inlineData: {
            data,
            mimeType: fixMimeType(mimeType, sourceUrl)
        }
    };
};

export function useImageGeneration(
    state: ProjectState,
    stateRef: React.MutableRefObject<ProjectState>,
    updateStateAndRecord: (updater: (prevState: ProjectState) => ProjectState) => void,
    userApiKey: string | null,
    setApiKeyModalOpen: (open: boolean) => void,
    isContinuityMode: boolean,
    setAgentState: (agent: 'director' | 'dop', status: AgentStatus, message?: string, stage?: string) => void,
    addProductionLog?: (sender: 'director' | 'dop' | 'user' | 'system', message: string, type?: string, stage?: string) => void,

    userId?: string,
    isOutfitLockMode?: boolean,
    addToGallery?: (image: string, type: string, prompt?: string, sourceId?: string) => void,
    isDOPEnabled?: boolean,
    validateRaccordWithVision?: (currentImage: string, prevImage: string, currentScene: Scene, prevScene: Scene, apiKey: string) => Promise<{ isValid: boolean; errors: { type: string; description: string }[]; correctionPrompt?: string; decision?: 'retry' | 'skip' | 'try_once' }>,
    makeRetryDecision?: (failedImage: string, referenceImage: string, originalPrompt: string, errors: { type: string; description: string }[], apiKey: string) => Promise<{ action: 'retry' | 'skip' | 'try_once'; reason: string; enhancedPrompt?: string; confidence: number }>
) {


    const [isBatchGenerating, setIsBatchGenerating] = useState(false);
    const [isStopping, setIsStopping] = useState(false);
    const stopRef = useRef(false);

    // Generation Lock: Track which scenes are currently being generated to prevent duplicates
    const generatingSceneIdsRef = useRef<Set<string>>(new Set());

    // [Fix] Signal stop when the hook instance is destroyed, key changes, or project changes
    React.useEffect(() => {
        return () => {
            console.log('[BatchGen] 🧹 Cleaning up generation state (key/project change)');
            stopRef.current = true;
            generatingSceneIdsRef.current.clear();
            setIsBatchGenerating(false);
            setIsStopping(false);
        };
    }, [userApiKey, state.projectName]);

    /**
     * Storyboard Mode: Find the best cascade reference image for visual consistency
     * Priority: Nearest KEY FRAME > Nearest any scene > Group conceptImage
     * - Looks for the nearest scene with an image in the SAME SceneGroup
     * - KEY FRAMES are prioritized as they are hero shots
     * - Falls back to group's conceptImage if no scene has image
     * - Returns undefined if no reference available (first scene in group)
     */
    const findCascadeReference = useCallback((
        currentScene: Scene,
        currentState: ProjectState
    ): string | undefined => {
        if (!currentScene.groupId) return undefined;

        // 1. Get ALL scenes in same group that have generated images AND are valid (no critical errors)
        const sameGroupScenes = (currentState.scenes || []).filter(
            s => s.groupId === currentScene.groupId &&
                s.generatedImage &&
                s.id !== currentScene.id &&
                // IGNORE scenes with Critical DOP Errors (Unfixable / Wrong Person) to prevent error propagation
                (!s.error || (!s.error.includes('UNFIXABLE') && !s.error.includes('DOP Skip')))
        );

        if (sameGroupScenes.length === 0) {
            // No scenes with images in this group - try conceptImage
            const group = currentState.sceneGroups?.find(g => g.id === currentScene.groupId);
            if (group?.conceptImage) {
                console.log(`[Cascade] Using group conceptImage as reference for scene ${currentScene.sceneNumber}`);
                return group.conceptImage;
            }
            return undefined;
        }

        const currentNum = parseInt(currentScene.sceneNumber);

        // 2. PRIORITY: Find nearest KEY FRAME (hero shot) first
        const keyFramesInGroup = sameGroupScenes.filter(s => s.isKeyFrame);
        if (keyFramesInGroup.length > 0) {
            // Find nearest key frame by scene number distance
            const sortedByDistance = keyFramesInGroup.sort((a, b) => {
                const distA = Math.abs(parseInt(a.sceneNumber) - currentNum);
                const distB = Math.abs(parseInt(b.sceneNumber) - currentNum);
                return distA - distB;
            });
            console.log(`[Cascade] Scene ${currentScene.sceneNumber} referencing KEY FRAME Scene ${sortedByDistance[0].sceneNumber} ⭐`);
            return sortedByDistance[0].generatedImage!;
        }

        // 3. Fallback: Find nearest scene BEFORE current (by sceneNumber)
        const beforeScenes = sameGroupScenes
            .filter(s => parseInt(s.sceneNumber) < currentNum)
            .sort((a, b) => parseInt(b.sceneNumber) - parseInt(a.sceneNumber));

        if (beforeScenes.length > 0) {
            console.log(`[Cascade] Scene ${currentScene.sceneNumber} referencing Scene ${beforeScenes[0].sceneNumber} for consistency`);
            return beforeScenes[0].generatedImage!;
        }

        // 4. If no scene before, check if any scene AFTER has image (edge case: regenerating earlier scene)
        const afterScenes = sameGroupScenes
            .filter(s => parseInt(s.sceneNumber) > currentNum)
            .sort((a, b) => parseInt(a.sceneNumber) - parseInt(b.sceneNumber));

        if (afterScenes.length > 0) {
            console.log(`[Cascade] Scene ${currentScene.sceneNumber} referencing Scene ${afterScenes[0].sceneNumber} (forward ref)`);
            return afterScenes[0].generatedImage!;
        }

        return undefined;
    }, []);

    const stopBatchGeneration = useCallback(() => {
        if (isBatchGenerating) {
            stopRef.current = true;
            setIsStopping(true);
        }
    }, [isBatchGenerating]);

    const callAIImageAPI = async (
        prompt: string,
        apiKey: string | null,
        model: string,
        aspectRatio: string,
        parts: any[] = [],
        imageSize: string = '1K',
        gommoCredentials?: { domain: string; accessToken: string }
    ): Promise<{ imageUrl: string; mediaId?: string }> => {
        const provider = getProviderFromModel(model);

        console.log(`[ImageGen] Provider: ${provider}, Model: ${model}`);
        console.log(`[ImageGen] Gommo credentials check:`, {
            domain: gommoCredentials?.domain || '(empty)',
            hasToken: !!gommoCredentials?.accessToken,
            tokenLength: gommoCredentials?.accessToken?.length || 0
        });

        // ═══════════════════════════════════════════════════════════════
        // 👑 IMPERIAL ULTRA PATH: Premium via vertex-key.com
        // ═══════════════════════════════════════════════════════════════
        if (provider === 'imperial') {
            console.log('[ImageGen] 🔴 Using IMPERIAL ULTRA provider');

            if (!isImperialUltraEnabled()) {
                console.warn('[ImageGen] ⚠️ Imperial Ultra not enabled, falling back to Gemini...');
                // Fall through to Gemini path below
            } else {
                const isHealthy = await checkImperialHealth();
                if (!isHealthy) {
                    console.warn('[ImageGen] ⚠️ Imperial Ultra unhealthy, falling back to Gemini...');
                } else {
                    // Get fallback chain for the selected model
                    const fallbackChain = getImageFallbackChain(model);
                    const modelsToTry = [model, ...fallbackChain];

                    for (let i = 0; i < modelsToTry.length; i++) {
                        const currentModel = modelsToTry[i];
                        const tierLabel = i === 0 ? '(primary)' : `(fallback #${i})`;

                        try {
                            const keySource = getImperialKeySource();
                            console.log(`[ImageGen] 👑 Imperial Request ${tierLabel}:`);
                            console.log(`  ├─ Model: ${currentModel}`);
                            console.log(`  ├─ Key Source: ${keySource.toUpperCase()}`);
                            console.log(`  └─ Aspect Ratio: ${aspectRatio}`);

                            // Extract reference image from parts if available
                            let imageContext: string | null = null;
                            if (parts.length > 0 && parts[0].inlineData?.data) {
                                imageContext = `data:${parts[0].inlineData.mimeType};base64,${parts[0].inlineData.data}`;
                            }

                            const result = await callImperialImage(prompt, {
                                model: currentModel,
                                aspectRatio: aspectRatio,
                                imageContext: imageContext
                            });

                            if (result.base64) {
                                console.log(`[ImageGen] 👑 ✅ Imperial image generated ${tierLabel} (base64)`);
                                return { imageUrl: base64ToBlobUrl(result.base64.split(',').pop() || result.base64, 'image/png') };
                            } else if (result.url) {
                                console.log(`[ImageGen] 👑 ✅ Imperial image generated ${tierLabel} (URL)`);
                                const base64 = await urlToBase64(result.url);
                                if (base64.startsWith('data:')) {
                                    const match = base64.match(/^data:([^;]+);base64,(.+)$/);
                                    if (match) {
                                        return { imageUrl: base64ToBlobUrl(match[2], match[1]) };
                                    }
                                }
                                return { imageUrl: base64 };
                            }
                            throw new Error('No image in Imperial response');
                        } catch (error: any) {
                            const errMsg = error.message || String(error);
                            const isRetryable = errMsg.includes('429') || errMsg.includes('503') ||
                                errMsg.includes('502') || errMsg.includes('queue') ||
                                errMsg.includes('RESOURCE_EXHAUSTED') || errMsg.includes('overloaded');

                            if (isRetryable && i < modelsToTry.length - 1) {
                                console.warn(`[ImageGen] ⚠️ ${currentModel} failed → trying next tier...`);
                                continue;
                            }

                            console.error(`[ImageGen] 👑 ❌ Imperial all tiers exhausted: ${errMsg}`);
                            // Fall through to Gemini
                            break;
                        }
                    }

                    console.log('[ImageGen] 📉 Imperial failed, falling back to Gemini...');
                }
            }

            // Fall through: If imperial failed or disabled, use Gemini with API key
            if (!apiKey) {
                throw new Error('Imperial Ultra không khả dụng và không có Gemini API Key để fallback.');
            }
            console.log('[ImageGen] 🔵 Fallback to GEMINI from Imperial');
            const ai = new GoogleGenAI({ apiKey: apiKey.trim() });
            const fullParts: any[] = [];
            if (prompt) fullParts.push({ text: prompt });
            fullParts.push(...parts);

            const response = await withRetry(async () => {
                return await ai.models.generateContent({
                    model: 'gemini-3-pro-image-preview',
                    contents: fullParts,
                    config: {
                        responseModalities: ["TEXT", "IMAGE"],
                        imageConfig: { aspectRatio: aspectRatio || "16:9" }
                    },
                });
            }, 'ImageGeneration-ImperialFallback', 3);

            const imagePart = response.candidates?.[0]?.content?.parts?.find((p: any) => p.inlineData);
            if (imagePart?.inlineData) {
                return { imageUrl: base64ToBlobUrl(imagePart.inlineData.data, imagePart.inlineData.mimeType) };
            }
            throw new Error('Không nhận được ảnh từ cả Imperial lẫn Gemini fallback.');
        }

        // ═══════════════════════════════════════════════════════════════
        // GOMMO PATH: Supports subjects array for Face ID references
        // ═══════════════════════════════════════════════════════════════
        if (provider === 'gommo' && gommoCredentials?.domain && gommoCredentials?.accessToken) {
            console.log('[ImageGen] 🟡 Using GOMMO provider');

            // Convert Gemini parts to Gommo subjects format
            // Gommo expects: { id_base?, url?, data? } where data is base64 WITHOUT prefix
            const subjects: Array<{ id_base?: string; url?: string; data?: string }> = [];

            for (let i = 0; i < parts.length; i++) {
                const part = parts[i];
                if (part.inlineData?.data && part.inlineData?.mimeType) {
                    // Gommo expects base64 WITHOUT the data:image/...;base64, prefix
                    const base64Data = part.inlineData.data;
                    subjects.push({ data: base64Data });
                }
            }

            if (subjects.length > 0) {
                console.log(`[ImageGen] 🎭 Converted ${subjects.length} reference image(s) to Gommo subjects`);
            }

            try {
                const client = new GommoAI(gommoCredentials.domain, gommoCredentials.accessToken);
                const gommoRatio = GommoAI.convertRatio(aspectRatio);

                // GOMMO IDENTITY INJECTION: Prepend instruction to match subject images
                // Gommo models need explicit instruction to use subjects for face/body
                let gommoPrompt = prompt;
                if (subjects.length > 0) {
                    const identityPrefix = `[IDENTITY LOCK] Use the provided reference image(s) as the ONLY source for character face and body. Match the face structure, features, and clothing EXACTLY from the reference. Do NOT generate a different face. `;
                    gommoPrompt = identityPrefix + prompt;
                    console.log('[ImageGen] 🔒 Added IDENTITY LOCK prefix for Gommo');
                }

                // Limit subjects to first 3 (Face, Body, Continuity) - too many confuses API
                const limitedSubjects = subjects.slice(0, 3);
                if (subjects.length > 3) {
                    console.log(`[ImageGen] ⚠️ Limiting subjects from ${subjects.length} to 3 for Gommo`);
                }

                // Map UI resolution to Gommo format
                const gommoResolution = imageSize as '1K' | '2K' | '4K';
                console.log(`[ImageGen] Gommo resolution setting: ${gommoResolution}`);

                // Generate image via Gommo (async with polling)
                const cdnUrl = await client.generateImage(gommoPrompt, {
                    ratio: gommoRatio,
                    resolution: gommoResolution,
                    model: model,
                    subjects: limitedSubjects.length > 0 ? limitedSubjects : undefined,
                    onProgress: (status, attempt) => {
                        console.log(`[Gommo] Polling ${attempt}/60: ${status}`);
                    }
                });

                // Convert CDN URL to blob URL for memory efficiency
                const base64Image = await urlToBase64(cdnUrl);
                console.log('[ImageGen] ✅ Gommo image generated successfully');
                // Convert to Blob URL to save RAM
                if (base64Image.startsWith('data:')) {
                    const match = base64Image.match(/^data:([^;]+);base64,(.+)$/);
                    if (match) {
                        return { imageUrl: base64ToBlobUrl(match[2], match[1]) };
                    }
                }
                return { imageUrl: base64Image };
            } catch (error: any) {
                console.error('[ImageGen] ❌ Gommo generation failed:', error.message);
                throw new Error(`Gommo Error: ${error.message}`);
            }
        }

        // ═══════════════════════════════════════════════════════════════
        // ERROR: Gommo model selected but credentials missing
        // ═══════════════════════════════════════════════════════════════
        if (provider === 'gommo') {
            console.error('[ImageGen] ❌ Gommo model selected but credentials missing!', {
                domain: gommoCredentials?.domain || '(empty)',
                token: gommoCredentials?.accessToken ? '(set)' : '(empty)'
            });
            throw new Error('Gommo credentials chưa được cấu hình. Vào Profile → Gommo AI để nhập Domain và Access Token.');
        }

        // ═══════════════════════════════════════════════════════════════
        // GEMINI PATH: Full multi-modal generation with image references
        // ═══════════════════════════════════════════════════════════════
        // Use Gemini API for all Gemini-provider models
        if (provider === 'gemini') {
            if (!apiKey) {
                if (gommoCredentials?.accessToken) {
                    throw new Error("Bạn đang chọn Model ảnh của hệ thống Gemini, nhưng chỉ mới nhập Key của Gommo. Vui lòng vào Cài đặt đổi Ảnh Model sang một Model của Gommo (có chữ 🟡), hoặc nhập thêm Gemini API Key.");
                } else {
                    throw new Error("Missing Credentials (API Key bật Gemini hoặc Gommo Token để dùng các model Gommo)");
                }
            }

            console.log('[ImageGen] 🔵 Using GEMINI provider');
            const ai = new GoogleGenAI({ apiKey: apiKey.trim() });

            // Build parts: Google pattern — text prompt + inline images as flat array
            const fullParts: any[] = [];
            if (prompt) fullParts.push({ text: prompt });
            fullParts.push(...parts);

            console.log(`[ImageGen] Generating with resolution: ${imageSize}, aspectRatio: ${aspectRatio}, parts: ${fullParts.length}`);

            // Wrap API call with retry for transient errors (500, 503)
            const response = await withRetry(async () => {
                return await ai.models.generateContent({
                    model: model,
                    contents: fullParts, // Flat array per Google SDK docs
                    config: {
                        responseModalities: ["TEXT", "IMAGE"], // Enable reasoning for face identity lock
                        imageConfig: {
                            aspectRatio: aspectRatio || "16:9",
                            imageSize: imageSize || '1K'
                        }
                    },
                });
            }, 'ImageGeneration', 3);

            const imagePart = response.candidates?.[0]?.content?.parts?.find((p: any) => p.inlineData);
            if (imagePart?.inlineData) {
                // Convert to Blob URL to save memory (from ~3MB base64 string to ~50 byte pointer)
                return { imageUrl: base64ToBlobUrl(imagePart.inlineData.data, imagePart.inlineData.mimeType) };
            } else {
                throw new Error("Không nhận được ảnh từ API.");
            }
        }

        throw new Error("Provider không hợp lệ hoặc thiếu Model.");
    };

    // referenceImage: Optional image URL to use as visual DNA reference (from another scene)
    const performImageGeneration = useCallback(async (
        sceneId: string,
        refinementPrompt?: string,
        fromManual: boolean = false,
        referenceImage?: string,
        baseImage?: string, // NEW: Optional base image for Img2Img editing
        negativePrompt?: string, // NEW: Negative constraints for DOP retries
        retryContext?: RetryContext // NEW: Smart Retry Context
    ) => {
        const currentState = stateRef.current;
        const currentSceneIndex = (currentState.scenes || []).findIndex(s => s.id === sceneId);
        const sceneToUpdate = (currentState.scenes || [])[currentSceneIndex];
        if (!sceneToUpdate) return;

        updateStateAndRecord(s => ({
            ...s,
            scenes: s.scenes.map(sc => sc.id === sceneId ? { ...sc, isGenerating: true, error: null, generationStartTime: Date.now(), generationDuration: undefined } : sc)
        }));

        const startTime = Date.now();
        console.log(`[ImageGen] Starting Generation for Scene ${sceneId}`, {
            refinementPrompt, fromManual, hasRetryContext: !!retryContext, retryReason: retryContext?.reason
        });

        try {
            // --- 1. GET STYLE PROMPT ---
            let styleInstruction = '';
            const currentGroupObj = currentState.sceneGroups?.find(g => g.id === sceneToUpdate.groupId);
            const effectiveStylePrompt = currentGroupObj?.stylePrompt || currentState.stylePrompt;

            // Use group's custom style if it has one, otherwise fallback to global
            const effectiveCustomStyle = (currentGroupObj?.stylePrompt === 'custom' && currentGroupObj?.customStyleInstruction)
                ? currentGroupObj.customStyleInstruction
                : currentState.customStyleInstruction;

            if (effectiveStylePrompt === 'custom') {
                styleInstruction = effectiveCustomStyle || '';
                console.log('[ImageGen] ✨ CUSTOM style check:', {
                    effectiveStylePrompt,
                    effectiveCustomStyle: effectiveCustomStyle?.substring(0, 50) + '...',
                    customStyleImage: currentState.customStyleImage ? '✅ Image attached' : '❌ No image',
                    stateCustomStyleInstruction: currentState.customStyleInstruction?.substring(0, 50) + '...'
                });
            } else {
                const selectedStyle = GLOBAL_STYLES.find(s => s.value === effectiveStylePrompt);
                styleInstruction = selectedStyle ? selectedStyle.prompt : '';
                console.log('[ImageGen] 🎨 PRESET style:', effectiveStylePrompt, '| Prompt:', styleInstruction?.substring(0, 50));
            }

            // --- 2. CINEMATOGRAPHY ---
            const cameraModelInfo = CAMERA_MODELS.find(c => c.value === currentState.cameraModel);
            const cameraPrompt = currentState.cameraModel === 'custom' ? (currentState.customCameraModel ? `Shot on ${currentState.customCameraModel}` : '') : (cameraModelInfo?.prompt || '');

            const effectiveLens = sceneToUpdate.lensOverride || currentState.defaultLens || '';
            const lensInfo = LENS_OPTIONS.find(l => l.value === effectiveLens);
            const lensPrompt = effectiveLens === 'custom' ? (sceneToUpdate.customLensOverride || currentState.customDefaultLens || '') : (lensInfo?.prompt || '');

            const angleInfo = CAMERA_ANGLES.find(a => a.value === (sceneToUpdate.cameraAngleOverride || ''));
            const anglePrompt = (sceneToUpdate.cameraAngleOverride === 'custom' ? sceneToUpdate.customCameraAngle : angleInfo?.label) || '';

            const activePreset = getPresetById(currentState.activeScriptPreset, currentState.customScriptPresets);
            const metaTokens = currentState.customMetaTokens || DEFAULT_META_TOKENS[activePreset?.category || 'custom'] || DEFAULT_META_TOKENS['custom'];

            const cinematographyPrompt = [cameraPrompt, lensPrompt, anglePrompt].filter(Boolean).join(', ');

            // Clean context from AI meta-instructions - broader regex
            let cleanedContext = (sceneToUpdate.contextDescription || '')
                .replace(/Referencing environment from.*?(consistency|logic|group|refgroup|nhất quán)\.?/gi, '')
                .replace(/Tham chiếu bối cảnh từ.*?(nhất quán|consistency)\.?/gi, '')
                .trim();

            // STRIP VEO-specific tokens (timestamps, SFX, Emotion) for image generation
            cleanedContext = cleanPromptForImageGen(cleanedContext);

            // STRIP character names from context if they are NOT selected for this scene
            const unselectedChars = (currentState.characters || []).filter(c => !(sceneToUpdate.characterIds || []).includes(c.id));
            unselectedChars.forEach(c => {
                if (!c.name) return;
                const escapedName = c.name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
                const regex = new RegExp(`\\b${escapedName}\\b`, 'gi');
                cleanedContext = cleanedContext.replace(regex, '');
            });
            cleanedContext = cleanedContext.replace(/\s+/g, ' ').trim();

            // --- PROMPT LENGTH OPTIMIZATION ---
            // Strip TAG MARKERS from cleanedContext but KEEP the visual content inside
            // CRITICAL: Tags like [LOCATION ANCHOR]...[/LOCATION ANCHOR] may contain
            // the ENTIRE visual description. Deleting them = losing scene context!
            // Strategy: 
            //   - Tags with VISUAL CONTENT (LOCATION ANCHOR, SCENE STATE MEMORY): Extract content, remove tag markers
            //   - Tags with SYSTEM DUPLICATES (DIRECTOR DNA, CAMERA STYLE, CHARACTER STYLE): Remove entirely (handled by dedicated vars)
            cleanedContext = cleanedContext
                // EXTRACT content from paired tags [TAG]content[/TAG] — keep content, remove markers
                .replace(/\[SCENE STATE MEMORY\]([\s\S]*?)\[\/SCENE STATE MEMORY\]/gi, '$1')
                .replace(/\[LOCATION ANCHOR\]([\s\S]*?)\[\/LOCATION ANCHOR\]/gi, '$1')
                // EXTRACT content from unpaired tags [TAG]: content... (content runs to next [ or end)
                .replace(/\[SCENE STATE MEMORY[^\]]*\]:?\s*/gi, '')
                .replace(/\[LOCATION ANCHOR[^\]]*\]:?\s*/gi, '')
                // REMOVE entirely — these are duplicates handled by directorDNAPrompt, cinematographyPrompt, authoritativeStyle
                .replace(/\[DIRECTOR DNA\][\s\S]*?\[\/DIRECTOR DNA\]/gi, '')
                .replace(/\[DIRECTOR DNA[^\]]*\]:?[^[]*(?=\[|$)/gi, '')
                .replace(/\[CAMERA STYLE\][\s\S]*?\[\/CAMERA STYLE\]/gi, '')
                .replace(/\[CAMERA STYLE[^\]]*\]:?[^[]*(?=\[|$)/gi, '')
                .replace(/\[CHARACTER STYLE\][\s\S]*?\[\/CHARACTER STYLE\]/gi, '')
                .replace(/\[CHARACTER STYLE[^\]]*\]:?[^[]*(?=\[|$)/gi, '')
                .trim();

            // Warn if context is excessively long
            if (cleanedContext.length > 8000) {
                console.warn('[ImageGen] ⚠️ LONG CONTEXT:', cleanedContext.length, 'chars - may slow generation');
                // Truncate to last 8000 chars to keep most relevant (recent) context
                cleanedContext = '...' + cleanedContext.slice(-7997);
            }


            const modelToUseForRefs = currentState.imageModel || 'gemini-3-pro-image-preview';
            const modelInfoForRefs = IMAGE_MODELS.find(m => m.value === modelToUseForRefs);
            const isHighRes = modelToUseForRefs === 'gemini-3-pro-image-preview';
            const supportsVisualRefs = modelInfoForRefs?.supportsSubject !== false;

            // --- REASONING STEP (Refinement/Edit Mode) ---
            // If we have a Base Image (Edit Mode) and a Command, we use "Gemini 3 Reasoning" to plan the edit first.
            let reasonedContext = null;
            if (baseImage && (refinementPrompt || sceneToUpdate.contextDescription) && isHighRes) {
                try {
                    const baseImgData = await safeGetImageData(baseImage);

                    // Detect Reference Image (for Composite / Transfer)
                    // Priority: Explicit arg -> Scene property
                    const refImgUrl = referenceImage || sceneToUpdate.referenceImage;
                    const refImgData = refImgUrl ? await safeGetImageData(refImgUrl) : null;

                    if (baseImgData && userApiKey) {
                        console.log('[Reasoning] 🧠 Analyzing Images + Request with Gemini Vision...');

                        const imagesToSend = [baseImgData];
                        let instructionExtra = "";

                        if (refImgData) {
                            imagesToSend.push(refImgData);
                            instructionExtra = `
IMAGE 2 IS A REFERENCE OBJECT/SOURCE.
- The User Command may ask to "use the object from Scene X" or "transfer the style".
- Look at IMAGE 2 to identify the specific object, texture, or detail requested.
- COMPOSITE instruction: Describe the scene from IMAGE 1, but include the object/element from IMAGE 2 as requested, ensuring it fits the lighting and perspective of IMAGE 1.
`;
                        }

                        const analysisPrompt = `Role: Expert VFX Supervisor & Prompt Engineer.
Task: The user wants to EDIT the attached IMAGE 1.
User Command: "${refinementPrompt || sceneToUpdate.contextDescription}".
Current Scene Context: "${sceneToUpdate.contextDescription}".
${instructionExtra}

INSTRUCTIONS:
1. Analyze IMAGE 1 (Context, Composition, Lighting, Subject).
${refImgData ? "2. Analyze IMAGE 2 (Reference Object/Detail)." : ""}
3. Interpret the User Command.
   - Does it ask to CHANGE the CAMERA ANGLE (e.g. "Zoom in", "Pan left", "High angle")?
   - Does it ask to CHANGE the POSE?
   - Or is it just adding/changing an object/detail?

4. Generate a precise Image Generation Prompt that:
   - IF CAMERA/POSE CHANGE REQUESTED: Describe the NEW angle/pose clearly.
   - IF NO CAMERA/POSE CHANGE: Start with "EDIT REQUEST: Keep the exact camera angle, subject pose, and lighting from the source image."
   - Describes the scene fully, integrating the changes NATURALISTICALLY.

OUTPUT ONLY THE PROMPT. DO NOT OUTPUT MARKDOWN OR EXPLANATION.`;

                        const reasonedPrompt = await callGeminiVisionReasoning(
                            userApiKey,
                            analysisPrompt,
                            imagesToSend,
                            'gemini-2.5-flash' // "Gemini 3 Reasoning"
                        );

                        if (reasonedPrompt) {
                            console.log('[Reasoning] ✨ Enhanced Prompt:', reasonedPrompt);
                            // Detect if angle change was requested
                            const isAngleChange = /zoom|pan|angle|close.?up|wide|medium|long|shot/i.test(reasonedPrompt);
                            console.log(`[Reasoning] 📐 Angle Change Detected: ${isAngleChange}`);
                            cleanedContext = reasonedPrompt.trim(); // Override context with smart prompt
                            reasonedContext = reasonedPrompt.trim();
                        }
                    }
                } catch (err) {
                    console.warn('[Reasoning] Failed:', err);
                }
            }


            // --- 3. CHARACTERS & PRODUCTS ---
            const selectedChars = (currentState.characters || []).filter(c => (sceneToUpdate.characterIds || []).includes(c.id));
            let charPrompt = '';
            const isDocumentary = activePreset?.category === 'documentary';

            // Check if any characters have identity reference images (needed across all branches)
            // Includes characterSheet (new), faceImage (legacy), masterImage (fallback)
            const hasCharFaceRefs = selectedChars.some(c => c.characterSheet || c.faceImage || c.bodyImage || c.masterImage);

            // --- STRIP CLOTHING CUES FROM CONTEXT (Character Outfit Consistency) ---
            // When characters have body reference images, remove implicit clothing descriptions
            // from context to prevent AI from substituting outfits based on scene description.
            // Principle: "Remove conflict" (llm-prompt-optimizer skill)
            if (selectedChars.some(c => c.bodyImage || c.characterSheet)) {
                const beforeStrip = cleanedContext;
                cleanedContext = cleanedContext
                    .replace(/,?\s*wearing\s+[^,.;]+/gi, '')
                    .replace(/,?\s*dressed\s+in\s+[^,.;]+/gi, '')
                    .replace(/,?\s*in\s+a\s+(jacket|shirt|dress|suit|uniform|coat|hoodie|sweater|blouse|t-shirt|jeans|pants|shorts|skirt)[^,.;]*/gi, '')
                    .replace(/,?\s*with\s+a\s+(hat|cap|scarf|tie|bowtie|glasses|sunglasses|backpack|purse|handbag)[^,.;]*/gi, '')
                    .replace(/\s+/g, ' ').trim();
                if (beforeStrip !== cleanedContext) {
                    console.log('[ImageGen] 👔 Stripped clothing cues from context (characters have body/sheet refs)');
                }
            }

            if (selectedChars.length > 0) {
                // Find group to check for overrides
                const group = sceneToUpdate.groupId
                    ? currentState.sceneGroups?.find(g => g.id === sceneToUpdate.groupId)
                    : null;

                const charDesc = selectedChars.map(c => {
                    const override = group?.outfitOverrides?.[c.id];
                    const visualState = sceneToUpdate.characterVisualStates?.[c.id];

                    let desc = `[${c.name}: ${c.description}`;

                    if (override) {
                        desc += `. MANDATORY OUTFIT OVERRIDE: ${override}. IGNORE PRIOR CLOTHING DETAILS`;
                    } else if (c.characterSheet || c.bodyImage) {
                        // EXACT OUTFIT LOCK: When character has visual references, prevent AI from improvising clothing
                        desc += `. ⚠️ EXACT OUTFIT MANDATORY: This character MUST wear the EXACT clothing/outfit shown in their reference image. Copy every detail: shirt/top color and pattern, pants/bottom style and color, footwear type and color, all accessories (glasses, hats, jewelry, bags, props). Do NOT change, substitute, or "adapt" the outfit to the scene context. The reference image outfit is NON-NEGOTIABLE.`;
                    }

                    if (visualState) {
                        desc += `. CURRENT CONDITION/STATE: ${visualState} (Apply this damage/dirt/state ON TOP of the outfit)`;
                    }

                    desc += `]`;
                    return desc;
                }).join(' ');

                const hasAnimal = selectedChars.some(c =>
                    /horse|snake|dog|cat|wolf|bird|lion|tiger|dragon|animal|creature|bear|eagle|fish|shark|whale/i.test(c.name) ||
                    /horse|snake|dog|cat|wolf|bird|lion|tiger|dragon|animal|creature|bear|eagle|fish|shark|whale/i.test(c.description)
                );

                const outfitConstraint = hasAnimal
                    ? '' // No outfit lock for animals
                    : ' (MANDATORY COSTUME LOCK: Character MUST be wearing the exact clothing/uniform shown in their FULL BODY reference image OR the specified OUTFIT OVERRIDE. ABSOLUTELY NO NAKEDNESS.)';

                // ═══════════════════════════════════════════════════════════════
                // FORCE REALISTIC: When characters have identity references (characterSheet/faceImage/masterImage),
                // BYPASS ALL non-realistic styles. Only "realistic-cinematic" is compatible with Face ID.
                // ═══════════════════════════════════════════════════════════════
                const isRealisticStyle = !currentState.globalCharacterStyleId ||
                    currentState.globalCharacterStyleId === 'realistic-cinematic' ||
                    currentState.globalCharacterStyleId === 'realistic' ||
                    currentState.globalCharacterStyleId.includes('realistic');

                if (hasCharFaceRefs && !isRealisticStyle) {
                    console.warn(`[ImageGen] ⚠️🚨 STYLE OVERRIDE: Characters have identity refs but style is "${currentState.globalCharacterStyleId}"`);
                    console.warn(`[ImageGen] ⚠️🚨 FORCING REALISTIC MODE — all non-realistic styles bypassed to preserve Face ID consistency`);
                }

                // ALL non-realistic styles are DISABLED when identity references exist
                const forceRealistic = hasCharFaceRefs && !isRealisticStyle;

                charPrompt = `Appearing Characters: ${charDesc}${outfitConstraint}`;

                // IDENTITY LOCK: When characters have reference images, enforce strict consistency
                if (hasCharFaceRefs) {
                    charPrompt += ` [IDENTITY LOCK - CRITICAL]: Keep EXACT facial features, bone structure, skin tone, hairstyle, and body proportions from reference images. NO variations, NO changes to face structure. Characters must be 100% recognizable from their reference sheets. Copy ALL clothing, accessories, and props EXACTLY as shown.`;
                }

                // FORCE REALISTIC: Override non-realistic styles when identity refs exist
                if (forceRealistic) {
                    charPrompt += ` !!! STYLE OVERRIDE: FORCE CINEMATIC REALISTIC STYLE. Ignore any non-realistic style instructions. Character identity references REQUIRE photorealistic rendering to maintain face consistency. !!!`;
                }
            } else if (isDocumentary) {
                // DOCUMENTARY MODE: Always use realistic style
                charPrompt = `DOCUMENTARY STYLE: Use realistic people fitting the scene context. Focus on storytelling through clothing and body language.`;
            } else {
                // EXPLICIT NO CHARACTER for macro/landscape shots (non-documentary)
                charPrompt = `STRICT NEGATIVE: NO PEOPLE, NO CHARACTERS, NO HUMANS, NO FACES, NO BODY PARTS. EXPLICITLY REMOVE ALL HUMAN ELEMENTS. FOCUS ONLY ON ${cleanedContext.toUpperCase() || 'ENVIRONMENT'}.`;
            }


            // --- 3.5 EXTRACT CORE ACTION ---
            // Simplified: cleanedContext already contains the full action.
            // No need for separate coreActionPrompt — it was duplicating cleanedContext.
            // If context has "->", extract just the action part for emphasis.
            let coreActionEmphasis = '';
            if (cleanedContext.includes('->')) {
                const parts = cleanedContext.split('->');
                coreActionEmphasis = `KEY ACTION: ${parts[parts.length - 1].trim()}.`;
            }

            // --- 4. OPTION C: SCENE-BY-SCENE POSE OVERRIDE (CRITICAL FOR CONTINUITY) ---
            // Extract SPECIFIC poses from VO text and enforce them at TOP of prompt
            const extractPoseFromVO = (voText: string): string[] => {
                if (!voText) return [];
                const poses: string[] = [];
                const vo = voText.toLowerCase();

                // Character position patterns
                if (vo.includes('lies face down') || vo.includes('face down')) {
                    poses.push('Character MUST be LYING FACE DOWN on the ground (NOT standing!)');
                }
                if (vo.includes('lying') || vo.includes('lies on')) {
                    poses.push('Character MUST be LYING DOWN (NOT standing or sitting!)');
                }
                if (vo.includes('kneels') || vo.includes('kneeling')) {
                    poses.push('Character MUST be KNEELING (on knees, NOT standing!)');
                }
                if (vo.includes('hands cuffed') || vo.includes('cuffed behind')) {
                    poses.push('Hands MUST be CUFFED BEHIND the back (restrained, not free)');
                }
                if (vo.includes('hands tremble') || vo.includes('trembling')) {
                    poses.push('Show TREMBLING/SHAKING hands (motion blur, nervous energy)');
                }

                // Prop positioning patterns
                if (vo.includes('on his face') || vo.includes('on her face') || vo.includes('wearing')) {
                    if (vo.includes('mask')) {
                        poses.push('Mask MUST be ON THE CHARACTER\'S FACE (worn, NOT on floor/table!)');
                    }
                }
                if (vo.includes('empty eye sockets')) {
                    poses.push('Focus on EMPTY EYE SOCKETS of the mask (dark voids, no eyes visible)');
                }
                if (vo.includes('radio crackles')) {
                    poses.push('Show RADIO device with visible static/activity indicators');
                }

                return poses;
            };

            const voText = sceneToUpdate.voiceOverText || cleanedContext;
            const poseOverrides = extractPoseFromVO(voText);
            let mandatoryPosePrompt = '';
            if (poseOverrides.length > 0) {
                mandatoryPosePrompt = `
!!! MANDATORY POSE/POSITION - DO NOT IGNORE !!!
${poseOverrides.map((p, i) => `${i + 1}. ${p}`).join('\n')}
!!! FAILURE TO FOLLOW THESE POSES = GENERATION FAILURE !!!
`;
                console.log('[ImageGen] 🎭 POSE OVERRIDE:', poseOverrides);
            }

            // --- 5. FINAL PROMPT CONSTRUCTION (Priority Order) ---
            // STYLE & NEGATIVE CONSTRAINTS (Authoritative)
            const isRealistic = effectiveStylePrompt === 'cinematic-realistic' || effectiveStylePrompt === 'vintage-film';
            const negativeStyle = isRealistic ? '!!! STRICT NEGATIVE: NO ANIME, NO CARTOON, NO 2D, NO DRAWING, NO ILLUSTRATION, NO PAINTING, NO CGI-LOOK !!!' : '';

            // ANATOMY NEGATIVE PROMPT - Prevent character deformations (extra hands, distorted bodies)
            const anatomyNegativePrompt = `!!! CRITICAL ANATOMY RULES - STRICTLY ENFORCED !!!
- NEGATIVE: extra fingers, fused fingers, deformed hands, mutated hands, extra hands
- NEGATIVE: extra arms, extra legs, extra limbs, disconnected limbs, floating limbs
- NEGATIVE: malformed, disfigured, bad anatomy, distorted body, gross proportions
- NEGATIVE: duplicate body parts, clone, asymmetrical face, crossed eyes
- EACH CHARACTER MUST HAVE: exactly 2 arms, exactly 2 legs, exactly 5 fingers per hand
- POSE MUST BE: anatomically correct, naturally proportioned, physically possible`;

            // EQUIPMENT NEGATIVE PROMPT - Prevent rendering of film production equipment
            // Root cause: Director presets contain literal equipment names ("camera rig", "gimbal")
            // that AI interprets as objects to render. This negative blocks them at prompt level.
            const equipmentNegativePrompt = `NEGATIVE: NO visible cameras, NO camera rigs, NO film equipment, NO tripods, NO dollies, NO crew members, NO boom microphones, NO lighting equipment, NO monitors, NO clapperboards. The scene should look like a PHOTOGRAPH, not a behind-the-scenes shot.`;


            // If Reasoning happened, it already built the style into the prompt. Don't override it brutally.
            const authoritativeStyle = reasonedContext
                ? "STYLE ADAPTATION: Follow the style described in the main prompt."
                : (baseImage || refinementPrompt)
                    ? "STYLE LOCK: MATCH SOURCE IMAGE."
                    : `AUTHORITATIVE STYLE: ${styleInstruction.toUpperCase()}.`;

            // Shot Scale (Angle) is the ABSOLUTE PRIORITY for composition
            // If Reasoning happened, trust IT to set the angle (it knows if user asked for a change).
            // If no reasoning but we have baseImage, maintain lock.
            // Otherwise, use UI selection.
            const scaleCmd = reasonedContext
                ? "" // Let Reasoning control the angle
                : (baseImage ? "COMPOSITION LOCK: MATCH SOURCE IMAGE EXACTLY." : (anglePrompt ? `SHOT SCALE: ${anglePrompt.toUpperCase()}.` : 'CINEMATIC WIDE SHOT.'));

            // NO DRIFT GUARD: Prevent "Chibi" or distortion if style is realistic
            const noDriftGuard = isRealistic ? "!!! MANDATORY CONSISTENCY: Maintain realistic human/object dimensions. NO DISTORTIONS. !!!" : "";

            // SCALE LOCK: If it's a close-up, reference the previous shot's scale
            let scaleLockInstruction = '';
            if (anglePrompt.toUpperCase().includes('CLOSE UP') || anglePrompt.toUpperCase().includes('POV')) {
                scaleLockInstruction = '[SCALE LOCK]: Reference the object/subject dimensions from previous wide shots. Match texture and relative size exactly. ';
            }

            // GLOBAL ENVIRONMENT ANCHOR (To prevent drift within group)
            let groupEnvAnchor = '';
            let timeWeatherLock = '';
            if (sceneToUpdate.groupId) {
                const groupObj = currentState.sceneGroups?.find(g => g.id === sceneToUpdate.groupId);
                if (groupObj) {
                    // SPATIAL ANCHORING LOGIC
                    let spatialStr = `GLOBAL SETTING: ${groupObj.description.toUpperCase()}.`;

                    if (sceneToUpdate.facingDirection && groupObj.spatialAnchors) {
                        const dir = sceneToUpdate.facingDirection === 'custom'
                            ? sceneToUpdate.customFacingDirection
                            : sceneToUpdate.facingDirection;

                        if (dir && groupObj.spatialAnchors[dir]) {
                            spatialStr += ` [CAMERA FACING ${dir}]: Background MUST show: ${groupObj.spatialAnchors[dir]}.`;
                        } else {
                            // Relaxed anchor: Allow cinematic re-arrangement but keep style
                            spatialStr += ` [SET CONSISTENCY]: Maintain cohesive architectural style and materials. Allow dynamic composition suited for the shot angle.`;
                        }
                    } else {
                        // Relaxed anchor for general scenes
                        spatialStr += ` [SET CONSISTENCY]: Maintain defining landmarks but optimize layout for cinematic composition.`;
                    }

                    groupEnvAnchor = spatialStr;

                    // TIME & WEATHER CONSISTENCY LOCK
                    const timeParts: string[] = [];

                    // Time of Day
                    if (groupObj.timeOfDay) {
                        const timeStr = groupObj.timeOfDay === 'custom'
                            ? (groupObj.customTimeOfDay || '')
                            : groupObj.timeOfDay.toUpperCase();
                        if (timeStr) timeParts.push(`TIME: ${timeStr}`);
                    }

                    // Weather
                    if (groupObj.weather) {
                        const weatherStr = groupObj.weather === 'custom'
                            ? (groupObj.customWeather || '')
                            : groupObj.weather.toUpperCase();
                        if (weatherStr) timeParts.push(`WEATHER: ${weatherStr}`);
                    }

                    // Lighting Mood
                    if (groupObj.lightingMood) {
                        timeParts.push(`LIGHTING: ${groupObj.lightingMood.toUpperCase()}`);
                    }

                    if (timeParts.length > 0) {
                        timeWeatherLock = `[GLOBAL ATMOSPHERE LOCK]: ${timeParts.join(', ')}. MANDATORY: ALL scenes in this group MUST have IDENTICAL lighting direction, shadow intensity, sky color, and atmospheric mood. No variations allowed.`;
                    }
                }
            }

            // --- 2.5 CONTINUITY ANALYSIS (Action Mapping) ---
            let continuityLinkInstruction = '';
            if (currentSceneIndex > 0 && userApiKey && isContinuityMode) {
                const prevScene = (currentState.scenes || [])[currentSceneIndex - 1];
                // Only analyze if within same group or logically connected
                if (prevScene.groupId === sceneToUpdate.groupId) {
                    try {
                        const transition = await analyzeSceneContinuity(
                            userApiKey,
                            { description: sceneToUpdate.contextDescription, action: cleanedContext, shotType: anglePrompt },
                            {
                                description: prevScene.contextDescription,
                                action: prevScene.actionDescription || prevScene.contextDescription,
                                shotType: prevScene.cameraAngleOverride,
                                imageUrl: prevScene.generatedImage || undefined
                            }
                        );
                        if (transition) {
                            continuityLinkInstruction = `[VISUAL BRIDGE - PREVIOUS SHOT CONNECTION]: ${transition}. (Maintain flow from previous shot).`;
                            console.log('[ImageGen] 🔗 Continuity instruction added:', transition);
                        }
                    } catch (err) {
                        console.warn('[ImageGen] Continuity analysis failed, skipping.');
                    }
                }
            }

            // --- 2.6 CHARACTER STATE CONTINUITY (Option B: Action Continuity) ---
            // Extract character positions/props from previous scene to maintain animation sequence consistency
            let characterStateContinuity = '';
            if (currentSceneIndex > 0) {
                const prevScene = (currentState.scenes || [])[currentSceneIndex - 1];
                if (prevScene && prevScene.contextDescription) {
                    characterStateContinuity = extractCharacterState(prevScene.contextDescription);
                    if (characterStateContinuity) {
                        console.log('[ImageGen] 🎭 Character State Continuity:', characterStateContinuity);
                    }
                }
            }

            // --- 2.7 ENVIRONMENT LOCK FROM PREVIOUS FRAME ---
            // Maintain general location consistency but allow visual variation
            let environmentLockPrompt = '';
            if (currentSceneIndex > 0) {
                const prevScene = (currentState.scenes || [])[currentSceneIndex - 1];
                if (prevScene?.generatedImage && prevScene.groupId === sceneToUpdate.groupId) {
                    // SOFTENED: Instead of "IDENTICAL", allow variation while maintaining location type
                    environmentLockPrompt = `[LOCATION CONTINUITY]: Same general location type as previous shot (indoor/outdoor, same building/area). Maintain consistent time of day and weather. Allow dynamic composition changes based on the text prompt.`;
                    console.log('[ImageGen] 🏠 Environment continuity enabled (soft mode)');
                }
            }

            // --- 2.8 3D CAMERA PROGRESSION ---
            // Auto-compute dynamic camera movement based on shot type changes (ONLY within same group)
            let cameraProgressionPrompt = '';
            if (currentSceneIndex > 0) {
                const prevScene = (currentState.scenes || [])[currentSceneIndex - 1];
                // Only apply camera progression within SAME GROUP
                if (prevScene?.groupId === sceneToUpdate.groupId) {
                    const prevShot = (prevScene?.cameraAngleOverride || 'wide').toLowerCase();
                    const currentShot = anglePrompt.toLowerCase();

                    // Determine shot categories
                    const getPrevCategory = () => {
                        if (prevShot.includes('wide') || prevShot.includes('establish')) return 'wide';
                        if (prevShot.includes('close') || prevShot.includes('detail')) return 'close';
                        if (prevShot.includes('medium') || prevShot.includes('mid')) return 'medium';
                        if (prevShot.includes('pov') || prevShot.includes('subjective')) return 'pov';
                        return 'neutral';
                    };
                    const getCurrentCategory = () => {
                        if (currentShot.includes('wide') || currentShot.includes('establish')) return 'wide';
                        if (currentShot.includes('close') || currentShot.includes('detail')) return 'close';
                        if (currentShot.includes('medium') || currentShot.includes('mid')) return 'medium';
                        if (currentShot.includes('pov') || currentShot.includes('subjective')) return 'pov';
                        return 'neutral';
                    };

                    const prevCat = getPrevCategory();
                    const currCat = getCurrentCategory();

                    // Camera transition map for 3D feel
                    const cameraTransitions: Record<string, string> = {
                        'wide_wide': 'Maintain wide framing with subtle 5-10° horizontal drift for visual variety.',
                        'wide_medium': 'Camera pushes in smoothly, rotating 20° to reveal subject detail.',
                        'wide_close': 'Camera pushes forward significantly, orbiting 30° for dramatic 3/4 profile angle.',
                        'wide_pov': 'Camera transitions to over-the-shoulder or first-person perspective.',
                        'medium_wide': 'Camera pulls back 45°, revealing environmental context.',
                        'medium_medium': 'Subtle camera orbit (15°) for dynamic feel while maintaining distance.',
                        'medium_close': 'Camera moves closer with 25° rotation for intimate detail.',
                        'close_wide': 'Camera pulls back dramatically, establishing new spatial relationship.',
                        'close_close': 'Shift angle 30-45° to show subject from different perspective.',
                        'close_medium': 'Camera pulls back slightly with horizontal pan.',
                        'pov_wide': 'Transition from subjective to objective wide shot.',
                        'pov_medium': 'Camera moves from behind character to frontal view.',
                        'pov_close': 'Camera moves from behind character to frontal close-up.',
                        'neutral_neutral': 'Camera orbits 20° for visual dynamism while maintaining subject focus.',
                    };

                    const transitionKey = `${prevCat}_${currCat}`;
                    const transitionDesc = cameraTransitions[transitionKey] || cameraTransitions['neutral_neutral'];

                    // === SPATIAL CONTEXT AWARENESS ===
                    // When camera changes from POV/OTS to frontal, the BACKGROUND must change!
                    // POV looking at kitchen → Frontal means we now see what character WAS looking at (living room, etc.)
                    let spatialBackgroundInstruction = '';

                    if (prevCat === 'pov' && (currCat === 'medium' || currCat === 'close' || currCat === 'wide')) {
                        spatialBackgroundInstruction = `SPATIAL REVERSAL: Previous was POV. Now FACING character — background REVERSES (show what was behind camera).`;
                        console.log('[ImageGen] 🔄 SPATIAL REVERSAL: POV → Frontal, background must change!');
                    }

                    // Reverse case: going FROM frontal TO POV
                    if ((prevCat === 'medium' || prevCat === 'close' || prevCat === 'wide') && currCat === 'pov') {
                        spatialBackgroundInstruction = `SPATIAL SHIFT: Now showing character's POV — background is what character FACES, back/shoulder may be in frame.`;
                        console.log('[ImageGen] 🔄 SPATIAL SHIFT: Frontal → POV, showing character\'s view!');
                    }

                    cameraProgressionPrompt = `[CAMERA]: ${transitionDesc} ${spatialBackgroundInstruction}`.trim();
                    console.log('[ImageGen] 🎥 Camera Progression:', `${prevCat} → ${currCat}`);
                }
            }


            // --- DIRECTOR DNA INJECTION ---
            let directorDNAPrompt = '';

            // Re-fetch director for logic use
            const allDirectors = Object.values(DIRECTOR_PRESETS).flat();
            const customDirectors = currentState.customDirectors || [];
            const activeDirector = [...allDirectors, ...customDirectors].find(d => d.id === currentState.activeDirectorId);

            // --- 6. DIRECTOR FILTERING (Allow Director to modify base prompt) ---
            // Director Presets can enforce their own negative prompts
            const directorNegative = activeDirector?.negativePrompt || '';

            // --- 7. DOP SMART RETRY INJECTION (Highest Priority) ---
            let dopCorrectionPrompt = '';
            let cameraAngleOverrideFromDOP = ''; // CRITICAL: Override UI camera when DOP requests angle fix
            if (retryContext) {
                dopCorrectionPrompt = getCorrectionPrompt(retryContext);
                console.log(`[ImageGen] 🔧 DOP Correction Injected: ${dopCorrectionPrompt}`);

                // CRITICAL FIX: If correction is for camera angle, OVERRIDE the UI cinematography settings
                if (retryContext.reason === 'wrong_angle' && retryContext.userNote) {
                    cameraAngleOverrideFromDOP = retryContext.userNote.toUpperCase();
                    console.log(`[ImageGen] 📷 CAMERA OVERRIDE FROM DOP: ${cameraAngleOverrideFromDOP} (replacing UI settings)`);
                }

                if (addProductionLog) {
                    addProductionLog('dop', `🔧 Applying Correction: ${retryContext.reason}`, 'info', 'retry_correction');
                }
            }

            if (activeDirector) {
                // SANITIZE: Strip literal camera equipment terms that cause AI to render
                // actual cameras/rigs in the image. Convert to cinematic EFFECT descriptions.
                // Principle: "Show, Don't Tell" (prompt-engineering-patterns skill)
                const sanitizeCameraTerms = (style: string): string => {
                    return style
                        .replace(/\bRotating camera rig\b/gi, 'smooth orbital tracking movement')
                        .replace(/\bPOV cockpit shots?\b/gi, 'immersive first-person perspective')
                        .replace(/\bPractical stunt coverage\b/gi, 'dynamic action framing')
                        .replace(/\bIMAX extreme wide\b/gi, 'epic ultra-wide panoramic framing')
                        .replace(/\bcamera rig\b/gi, 'smooth tracking')
                        .replace(/\bcamera trap\b/gi, 'hidden perspective')
                        .replace(/\b(gimbal|steadicam)\b/gi, 'smooth cinematic movement')
                        .replace(/\b(crane|jib)\s/gi, 'elevated sweeping ')
                        .replace(/\bdolly track\b/gi, 'smooth forward movement')
                        .replace(/\bslider\b/gi, 'lateral glide')
                        .replace(/\bring light\b/gi, 'circular catchlight')
                        .replace(/\bLED wall\b/gi, 'ambient environment lighting')
                        .replace(/\baction cam\b/gi, 'immersive POV')
                        .replace(/\bmulti-camera\b/gi, 'multi-angle')
                        .replace(/\binterrotron\b/gi, 'direct-to-lens intimate');
                };

                // Auto-detect Camera Only mode:
                // 1. If explicitly enabled via directorCameraOnlyMode
                // 2. OR if user has custom Meta Tokens (they want their own color grading)
                const hasCustomMetaTokens = currentState.customMetaTokens && currentState.customMetaTokens.trim().length > 0;
                const useCameraOnlyMode = currentState.directorCameraOnlyMode || hasCustomMetaTokens;

                if (useCameraOnlyMode) {
                    // Camera Only Mode: Only inject camera techniques, skip color DNA
                    if (activeDirector.signatureCameraStyle) {
                        const sanitizedCamera = sanitizeCameraTerms(activeDirector.signatureCameraStyle);
                        directorDNAPrompt = `[DIRECTOR CAMERA - ${activeDirector.name.toUpperCase()}]: Apply this director's CAMERA TECHNIQUES and FRAMING STYLE: ${sanitizedCamera}. COLOR GRADING follows user's Meta Tokens/Style settings, NOT this director's color palette.`;
                        console.log('[ImageGen] 🎬 Director CAMERA ONLY injected (auto-detect: customMetaTokens=' + hasCustomMetaTokens + '):', activeDirector.name, '| Camera:', sanitizedCamera);
                    }
                } else {
                    // Full DNA Mode (default): Inject both color and camera
                    const cameraStyle = activeDirector.signatureCameraStyle
                        ? `SIGNATURE CAMERA: ${sanitizeCameraTerms(activeDirector.signatureCameraStyle)}.`
                        : '';
                    directorDNAPrompt = `[DIRECTORIAL VISION - ${activeDirector.name.toUpperCase()}]: MANDATORY CINEMATIC STYLE. Visual DNA: ${activeDirector.dna}. ${cameraStyle} ${activeDirector.description}. ALL visual elements and camera work must reflect this director's signature style.`;
                    console.log('[ImageGen] 🎬 Director FULL DNA injected:', activeDirector.name, '| DNA:', activeDirector.dna, '| Camera:', activeDirector.signatureCameraStyle);
                }
            }

            // --- SUPPRESS generic camera progression when Director provides specific techniques ---
            // Principle: Avoid conflicting instructions (llm-prompt-optimizer skill)
            // "Camera orbits 20°" conflicts with director techniques like "Static observation shots"
            if (activeDirector?.signatureCameraStyle && cameraProgressionPrompt.includes('Camera orbits')) {
                console.log('[ImageGen] 🎬 Suppressing generic camera progression — Director provides specific techniques');
                cameraProgressionPrompt = '';
            }

            // --- DOP RESEARCH NOTES INJECTION (Session Memory) ---
            let dopResearchPrompt = '';
            if (currentState.researchNotes?.dop) {
                dopResearchPrompt = `[USER DOP NOTES - MANDATORY CINEMATOGRAPHY GUIDE]: ${currentState.researchNotes.dop}. Apply these lighting, camera angle, and transition guidelines to this scene.`;
                console.log('[ImageGen] 📹 DOP Research Notes injected:', currentState.researchNotes?.dop?.substring(0, 50) + '...');
            }

            // --- GLOBAL STORY CONTEXT INJECTION (World Building) ---
            let globalStoryPrompt = '';
            if (currentState.researchNotes?.story) {
                globalStoryPrompt = `[GLOBAL STORY CONTEXT - MANDATORY WORLD SETTING]: ${currentState.researchNotes.story}. The scene must strictly exist within this specific world/universe. Align all architecture, technology, and atmosphere with this context.`;
                console.log('[ImageGen] 🌍 Global Story Context injected:', currentState.researchNotes?.story?.substring(0, 50) + '...');
            }

            // --- ANTI-COLLAGE INSTRUCTION ---
            // Condensed from ~80 tokens to ~15 — AI image models understand short constraints well
            const antiCollagePromptFull = `!!! ONE SINGLE FRAME ONLY. NO collage, grid, split, storyboard, or multi-panel. ONE continuous composition. !!!`;
            const antiCollagePromptShort = `!!! SINGLE IMAGE ONLY - NO COLLAGES/GRIDS !!!`;

            // === DETERMINE PROVIDER FOR PROMPT OPTIMIZATION ===
            const selectedModel = IMAGE_MODELS.find(m => m.value === currentState.imageModel);
            const promptProvider = selectedModel?.provider || 'gemini';

            let finalImagePrompt: string;

            if (promptProvider === 'gommo') {
                // ═══════════════════════════════════════════════════════════════
                // GOMMO PROMPT: Style-first, concise, prioritize early tokens
                // Many Gommo models truncate or prioritize beginning of prompt
                // ═══════════════════════════════════════════════════════════════
                // GOMMO PROMPT: Subject-first, prioritize Visual Content
                // Re-ordered to put Action and Characters before Style to fix logic/consistency
                // ═══════════════════════════════════════════════════════════════
                finalImagePrompt = `${dopCorrectionPrompt ? `!!! DOP CORRECTION: ${dopCorrectionPrompt} !!! ` : ''}${antiCollagePromptShort} SUBJECT & ACTION: ${coreActionEmphasis} ${cleanedContext}. CHARACTERS: ${charPrompt}. ENVIRONMENT: ${groupEnvAnchor} ${timeWeatherLock}. STYLE: ${authoritativeStyle} ${directorDNAPrompt} ${metaTokens}. CAMERA: ${cinematographyPrompt || 'Auto'}.`.trim();
                console.log('[ImageGen] 🟡 GOMMO prompt (subject-first optimized)');
            } else {
                // ═══════════════════════════════════════════════════════════════
                // GEMINI PROMPT: Context-First Architecture
                // Structure: [Rules] -> [Visual Core (Who/What/Action)] -> [Where] -> [How (Style/Cam)]
                // Fixes "Logic not correct" by prioritizing Action/Context over Style headers.
                // ═══════════════════════════════════════════════════════════════

                // CRITICAL: Camera priority chain (Instruction Hierarchy principle):
                // 1. DOP Correction override (highest)
                // 2. User-selected camera angle (explicit choice)
                // 3. Director's signature camera style (when user chose AUTO)
                // 4. Fallback 'High Quality'
                const isUserCameraAuto = !cinematographyPrompt || cinematographyPrompt === 'Auto' || cinematographyPrompt.trim() === '';
                const directorCameraFallback = (isUserCameraAuto && activeDirector?.signatureCameraStyle)
                    ? `Director ${activeDirector.name} technique: ${activeDirector.signatureCameraStyle}`
                    : '';
                const effectiveCameraPrompt = cameraAngleOverrideFromDOP || cinematographyPrompt || directorCameraFallback || 'High Quality';

                if (directorCameraFallback && !cameraAngleOverrideFromDOP && isUserCameraAuto) {
                    console.log(`[ImageGen] 🎬 Camera AUTO → Using Director ${activeDirector?.name} technique as camera instruction`);
                }

                const cameraOverrideNote = cameraAngleOverrideFromDOP
                    ? `!!! CAMERA ANGLE OVERRIDE FROM DOP CORRECTION: ${cameraAngleOverrideFromDOP} - IGNORE ALL OTHER CAMERA SETTINGS !!!`
                    : '';

                // Prompt structure follows Instruction Hierarchy (prompt-engineering-patterns skill):
                // [Rules/Constraints] → [Director Vision] → [Visual Core] → [Camera] → [Characters] → [Environment] → [Style]
                finalImagePrompt = `
${dopCorrectionPrompt ? `!!! DOP CORRECTION: ${dopCorrectionPrompt} !!!` : ''}
${cameraOverrideNote}
${mandatoryPosePrompt}
${antiCollagePromptFull}
${negativeStyle}
${anatomyNegativePrompt}
${equipmentNegativePrompt}

${directorDNAPrompt}

[CHARACTERS & APPEARANCE - HIGHEST IDENTITY PRIORITY]:
${charPrompt}

[VISUAL CORE - SUBJECT & ACTION]:
${cleanedContext}
${coreActionEmphasis}
${characterStateContinuity}
${continuityLinkInstruction}
${environmentLockPrompt}

[CAMERA - MANDATORY FRAMING]:
${cameraAngleOverrideFromDOP ? `FORCED CAMERA: ${cameraAngleOverrideFromDOP} (DOP OVERRIDE - MUST USE THIS EXACT ANGLE)` : scaleCmd} ${scaleLockInstruction} ${noDriftGuard}
${cameraProgressionPrompt}
CAMERA: ${effectiveCameraPrompt}

[ENVIRONMENT & ATMOSPHERE]:
${groupEnvAnchor}
${timeWeatherLock}
${globalStoryPrompt}

[CINEMATOGRAPHY & STYLE]:
${dopResearchPrompt}
${authoritativeStyle}
STYLE MOOD: ${metaTokens}`.trim().replace(/\n+/g, ' '); // Flatten to single line for API stability
                console.log('[ImageGen] 🔵 GEMINI prompt (Context-First Re-ordered)');
            }

            console.log('[ImageGen] 📝 Prompt Preview (first 300 chars):', finalImagePrompt?.substring(0, 300) || '(empty prompt)');

            // PROP ANCHOR TEXT INJECTION (High Priority)
            if (sceneToUpdate.referenceImage && sceneToUpdate.referenceImageDescription) {
                finalImagePrompt = `!!! MANDATORY OBJECT LOCK: ${sceneToUpdate.referenceImageDescription.toUpperCase()} !!! Draw the following objects EXACTLY as shown in the [AUTHORITATIVE_VISUAL_REFERENCE] image: ${sceneToUpdate.referenceImageDescription.toUpperCase()}. Match design, material, and color. ${finalImagePrompt}`;
            }

            // AUTO-DETECT OBJECT INSERTION FROM CONTEXT
            const objectInsertionMatch = cleanedContext.match(/(?:sits|placed|lying|resting)\s+(?:a|the)\s+([a-zA-Z\s]+?)\s+(?:on|in|at)\s+(?:the|a)\s+([a-zA-Z\s]+)/i);
            if (objectInsertionMatch) {
                const [_, objName, locName] = objectInsertionMatch;
                finalImagePrompt = `!!! PRIORITY EDIT: COMPOSITE A ${objName.toUpperCase()} ONTOP OF THE EXISTING ${locName.toUpperCase()} !!! 
                1. RENDER the ${objName} clearly.
                2. KEEP the ${locName} VISIBLE underneath the ${objName}.
                3. DO NOT REMOVE or REPLACE the ${locName}. 
                ${finalImagePrompt}`;
            }

            if (refinementPrompt) {
                finalImagePrompt = `REFINEMENT: ${refinementPrompt}. BASE PROMPT: ${finalImagePrompt}`;
            }

            if (negativePrompt) {
                finalImagePrompt = `${finalImagePrompt} NEGATIVE CONSTRAINTS (AVOID THESE): ${negativePrompt}`;
            }

            // --- 5. CONTINUITY & MULTI-IMAGE REFERENCES ---
            const parts: any[] = [];

            // 5.0.0 BASE IMAGE (CANVAS) - MUST BE FIRST FOR EDITING
            // Placing the base image first tells the model this is the "Subject" to modify.
            if (baseImage) {
                const baseImgData = await safeGetImageData(baseImage);
                if (baseImgData) {
                    console.log('[ImageGen] 🖼️ Base Image Editing Mode: Injecting as PRIMARY input.');
                    parts.push(createInlineData(baseImgData.data, baseImgData.mimeType));
                    parts.push({ text: `Using the provided image as the base scene, please EDIT it according to the instructions. Retain the original composition, lighting, and subject pose unless explicitly asked to change them.` });
                }
            }
            let continuityInstruction = '';
            const isPro = currentState.imageModel === 'gemini-3-pro-image-preview';

            // 5.0 DNA REFERENCE IMAGE INJECTION (From Director Chat - SYNC/REGENERATE)
            // This is a VERY HIGH PRIORITY reference - the user explicitly asked to match this scene
            if (referenceImage) {
                const dnaImgData = await safeGetImageData(referenceImage);
                if (dnaImgData) {
                    // Check if this is COMPOSITE mode (has object description) or STYLE mode
                    const objectToExtract = sceneToUpdate.referenceImageDescription;

                    if (objectToExtract) {
                        // COMPOSITE MODE: Extract specific object from reference
                        const refLabel = 'OBJECT_SOURCE_IMAGE';
                        parts.push({
                            text: `[${refLabel}]: !!! EXTRACT OBJECT FROM THIS IMAGE !!!
Look at this reference image and FIND the object: "${objectToExtract}".
COPY the EXACT appearance of "${objectToExtract}" (color, texture, shape, details) from THIS image.
ADD this object to the BASE scene (the first image) in a natural position.
DO NOT copy the background or other elements from this reference - ONLY the specified object.`
                        });
                        parts.push(createInlineData(dnaImgData.data, dnaImgData.mimeType));
                        continuityInstruction += `(COMPOSITE: Add "${objectToExtract}" from reference) `;
                        console.log('[ImageGen] 🎯 COMPOSITE Mode: Extracting object:', objectToExtract);
                    } else {
                        // STYLE MODE: Match visual DNA/style - SOFTENED to allow scene variation
                        const refLabel = 'STYLE_REFERENCE';
                        parts.push({
                            text: `[${refLabel}]: STYLE REFERENCE (NOT A COPY TARGET)
This image shows the VISUAL STYLE for this project. Use it as a LOOSE guide for:
- General color temperature (warm/cool)
- Lighting mood (soft/harsh)
- Overall render aesthetic

⚠️ CRITICAL RULES:
1. TEXT PROMPT IS PRIMARY - Follow the text description for WHAT to create
2. CREATE A NEW SCENE - Do NOT recreate or copy this reference image
3. DIFFERENT CONTENT EXPECTED - The text prompt describes a DIFFERENT scene/action/location
4. STYLE ONLY - Only carry over the general visual "feel", not the actual content

The text prompt below describes the ACTUAL scene you must create.` });
                        parts.push(createInlineData(dnaImgData.data, dnaImgData.mimeType));
                        continuityInstruction += '(STYLE REF) ';
                        console.log('[ImageGen] 🧬 DNA Reference Image injected (SOFT mode for variation)');
                    }
                }
            }

            // 5.0.1 BASE IMAGE INJECTION (For Img2Img / Editing)
            // If baseImage is provided, this is an EDIT operation, not a generation from scratch.


            // 5a. CHARACTER IDENTITY — INJECT FIRST (Gemini weights early references more)
            // Face ID and Body refs are placed BEFORE style/environment so model prioritizes identity.
            // Single injection only — no duplicates.
            const prevScene = currentSceneIndex > 0 ? (currentState.scenes || [])[currentSceneIndex - 1] : null;
            const prevSceneCharIds = prevScene?.characterIds || [];

            if (selectedChars.length > 0) {
                console.log('[ImageGen] 🎭 CHARACTER REFERENCE CHECK:');
                selectedChars.forEach(c => {
                    console.log(`  - ${c.name}: characterSheet=${c.characterSheet ? '✅' : '❌'}, faceImage=${c.faceImage ? '✅' : '❌'}, bodyImage=${c.bodyImage ? '✅' : '❌'}, masterImage=${c.masterImage ? '✅' : '❌'}`);
                });
            }

            // ═══════════════════════════════════════════════════════════════
            // FACE ID + CHARACTER SHEET — Injected FIRST for maximum identity priority
            // NEW: Character Sheet (4×2 grid) replaces old faceImage/bodyImage
            // Fallback chain: characterSheet → faceImage → masterImage
            // ═══════════════════════════════════════════════════════════════
            for (const char of selectedChars) {
                // Priority: characterSheet > faceImage > masterImage
                const identityRef = char.characterSheet || char.faceImage || char.masterImage;
                const source = char.characterSheet ? 'characterSheet'
                    : char.faceImage ? 'faceImage'
                        : char.masterImage ? 'masterImage (fallback)'
                            : null;

                if (identityRef && source) {
                    console.log(`[ImageGen] 🔍 Loading ${source} for ${char.name}: ${identityRef.substring(0, 60)}...`);
                    const identityData = await safeGetImageData(identityRef);
                    if (identityData) {
                        const isReentry = !prevSceneCharIds.includes(char.id);
                        const isSheet = source === 'characterSheet';
                        // Character Sheet already contains face + body + multiple angles
                        const instruction = isSheet
                            ? `🔒 [COMPLETE CHARACTER REFERENCE SHEET - ${char.name.toUpperCase()}]: This image shows the DEFINITIVE appearance of "${char.name}" from multiple angles.
!!! COPY EVERYTHING EXACTLY !!!
1. FACE: Same facial structure, eyes, nose, mouth, skin tone, wrinkles/marks
2. HAIR: Same hairstyle, color, length, texture
3. CLOTHING/OUTFIT: MUST wear the EXACT SAME clothes shown - same shirt/top (color, pattern, material), same pants/bottoms (style, color), same footwear (type, color)
4. ACCESSORIES: Copy ALL accessories exactly - glasses, hats, jewelry, bags, belts, props (coffee mug, leash, etc.)
5. BODY: Same build, proportions, posture
!!! DO NOT substitute, modify, or "adapt" ANY clothing or accessories based on the scene context. The outfit in this reference sheet is NON-NEGOTIABLE. !!!
${isReentry ? 'This character is re-entering the scene — use this exact appearance.' : ''}`
                            : `🔒 [IDENTITY REFERENCE - ${char.name.toUpperCase()}]: This image is the AUTHORITATIVE visual identity for "${char.name}".
!!! STRICT IDENTITY LOCK !!!
1. FACE: Copy the EXACT facial structure, eyes, nose, mouth, skin tone, age marks
2. HAIR: Same hairstyle, color, length — NO changes
3. BODY: Same build and proportions
4. CLOTHING: Wear the EXACT outfit shown — same colors, patterns, materials
5. ACCESSORIES: Copy ALL visible accessories exactly
Do NOT generate a different face. Do NOT create a "similar" face. This EXACT person must appear.
${isReentry ? 'This character is re-entering the scene — use this exact appearance.' : ''}`;

                        parts.push({ text: instruction });
                        parts.push(createInlineData(identityData.data, identityData.mimeType));
                        console.log(`[ImageGen] 🔒 IDENTITY injected for ${char.name} ✅ via ${source} (${identityData.mimeType}, ${Math.round(identityData.data.length / 1024)}KB)`);
                    } else {
                        console.error(`[ImageGen] ❌ IDENTITY FAILED for ${char.name} — safeGetImageData returned null! URL was: ${identityRef.substring(0, 80)}`);
                    }
                } else {
                    console.warn(`[ImageGen] ⚠️ ${char.name} has NO characterSheet, NO faceImage, NO masterImage — cannot inject identity`);
                }
            }

            // BODY/OUTFIT — Only inject if NO characterSheet (sheet already has body angles)
            for (const char of selectedChars) {
                // Skip body refs if characterSheet exists — it already contains all angles
                if (char.characterSheet) {
                    console.log(`[ImageGen] ℹ️ Skipping body refs for ${char.name} — characterSheet covers all angles`);
                    continue;
                }

                const bodyRefs: { type: string, img: string }[] = [];
                if (char.bodyImage) {
                    bodyRefs.push({ type: 'FULL BODY', img: char.bodyImage });
                } else if (char.masterImage && !char.faceImage) {
                    // FALLBACK: Use masterImage as body reference when no bodyImage AND no faceImage
                    // (If faceImage exists, identity was already injected above — masterImage adds nothing new)
                    bodyRefs.push({ type: 'FULL BODY (master fallback)', img: char.masterImage });
                    console.log(`[ImageGen] 🔄 Using masterImage as BODY fallback for ${char.name}`);
                }
                if (isPro) {
                    if (char.sideImage) bodyRefs.push({ type: 'SIDE VIEW', img: char.sideImage });
                    if (char.backImage) bodyRefs.push({ type: 'BACK VIEW', img: char.backImage });
                }
                if (bodyRefs.length === 0) continue;

                const refDataArray = await Promise.all(
                    bodyRefs.map(ref => safeGetImageData(ref.img).then(data => ({ ref, data })))
                );
                for (const { ref, data: imgData } of refDataArray) {
                    if (imgData) {
                        parts.push({ text: `${char.name}'s outfit reference (${ref.type}). Keep this clothing exactly.` });
                        parts.push(createInlineData(imgData.data, imgData.mimeType));
                    }
                }
            }
            // 5b. STYLE REFERENCE IMAGE
            // Google pattern: "Apply style of [ref2] to subject in [ref1] while maintaining facial features"
            // FIX: Use effectiveStylePrompt for consistency with earlier logic
            console.log('[ImageGen] 🖼️ Style Image Check:', {
                effectiveStylePrompt,
                hasCustomStyleImage: !!currentState.customStyleImage,
                customStyleImagePreview: currentState.customStyleImage?.substring(0, 50) + '...'
            });
            if (effectiveStylePrompt === 'custom' && currentState.customStyleImage) {
                const imgData = await safeGetImageData(currentState.customStyleImage);
                const charNames = selectedChars.map(c => c.name).join(', ');
                if (imgData) {
                    parts.push({ text: `[STYLE_REFERENCE]: Apply ONLY the artistic rendering style of this image (shading, colors, texture) while RIGIDLY MAINTAINING the facial identity from ${charNames ? `IDENTITY references for ${charNames}` : 'above'}. DO NOT let this image influence the person's face structure or identity.` });
                    parts.push(createInlineData(imgData.data, imgData.mimeType));
                    continuityInstruction += `(STYLE ISOLATION: APPLY STYLE TO ENVIRONMENT/RENDER ONLY) `;
                    console.log('[ImageGen] ✅ Style Image INJECTED into prompt');
                } else {
                    console.warn('[ImageGen] ⚠️ Style Image could not be loaded');
                }
            }

            // 5c. FACE OVERRIDE removed — was duplicating face data.
            // Identity is enforced in STEP 1 below with the strongest instruction.

            // 5d. ABSOLUTE SET LOCK (Master Anchor + Continuity Anchor)
            if (sceneToUpdate.groupId) {
                const groupObj = currentState.sceneGroups?.find(g => g.id === sceneToUpdate.groupId);

                // SAME LOCATION LOCK: Same environment, but camera angle MUST vary
                if (groupObj) {
                    const sameLocationLock = `!!! SAME LOCATION LOCK !!! This scene is part of location group "${groupObj.name}". 
ALL SCENES IN THIS GROUP SHARE THE SAME PHYSICAL ENVIRONMENT: ${groupObj.description}.
MAINTAIN environment identity:
- Same architectural style, wall materials/colors, ceiling type
- Same lighting quality and color temperature
- Same time of day: ${groupObj.timeOfDay || 'consistent with group'}
DO NOT invent new environments or change the location. This is NOT a different place.
!!! CRITICAL: CAMERA ANGLE MUST CHANGE BETWEEN SHOTS !!!
Each scene must have a DIFFERENT camera angle, framing, and composition. Follow the camera instruction in this prompt. Do NOT repeat the same wide establishing shot for every scene.`;
                    continuityInstruction += sameLocationLock;
                }

                // CONCEPT IMAGE ANCHOR: Use for ALL scenes in group (CRITICAL - not just after first)
                // Priority: Location Library > Group's own conceptImage
                const effectiveConceptImage = (() => {
                    // Check Location Library first
                    if (groupObj?.locationId && currentState.locations) {
                        const location = currentState.locations.find(l => l.id === groupObj.locationId);
                        if (location?.conceptImage) {
                            console.log(`[ImageGen] 📍 Using shared Location concept: ${location.name}`);
                            return location.conceptImage;
                        }
                    }
                    // Fallback to group's own concept
                    return groupObj?.conceptImage;
                })();

                if (effectiveConceptImage) {
                    const imgData = await safeGetImageData(effectiveConceptImage);
                    if (imgData) {
                        const refLabel = `MANDATORY_LOCATION_TEMPLATE`;
                        parts.push({ text: `[${refLabel}]: !!! CRITICAL ENVIRONMENT ANCHOR !!! This concept image defines the EXACT environment for ALL scenes in this location group. EVERY shot must exist within this space. Match: architectural style, layout, color palette, lighting, textures, and geometry. CHARACTER APPEARANCE comes from separate IDENTITY references - only use this for ENVIRONMENT. This location must be IDENTICAL across all scenes in the group.` });
                        parts.push(createInlineData(imgData.data, imgData.mimeType));
                        continuityInstruction += `(CONCEPT ENVIRONMENT ENFORCED) `;
                    }
                } else if (groupObj) {
                    // WARN: No concept image - add stronger text-based instruction
                    console.warn(`[ImageGen] ⚠️ Group "${groupObj.name}" has no concept image. Environment may vary.`);
                    continuityInstruction += `[NO CONCEPT IMAGE]: Infer environment from the GLOBAL SETTING described above. Do NOT hallucinate different locations. `;
                }

                // FIRST SCENE BACKUP: REMOVED — injecting any previous scene image causes
                // the model to clone the exact same composition. Environment consistency
                // is handled by Location Lock text description + Concept Image (if exists).
                // Text-only approach gives the model freedom to compose different angles.

                if (continuityInstruction) {
                    continuityInstruction = `ENVIRONMENT REFERENCE: Background elements only. Character appearance from IDENTITY references. ${continuityInstruction}`;
                }
            }


            // 5c. CHARACTER REFERENCES already injected in 5a above (Face ID + Body)
            // Moved to top of parts[] for maximum Gemini identity priority
            let referencePreamble = '';

            const selectedProducts = (currentState.products || []).filter(p => (sceneToUpdate.productIds || []).includes(p.id));
            for (const prod of selectedProducts) {
                const prodRefs: { type: string, img: string }[] = [];
                if (prod.views?.front) prodRefs.push({ type: 'FRONT VIEW', img: prod.views.front });

                // Add more views if using Pro
                if (isPro) {
                    const sideImg = prod.views?.left || prod.views?.right;
                    if (sideImg) prodRefs.push({ type: 'SIDE VIEW', img: sideImg });
                    if (prod.views?.back) prodRefs.push({ type: 'BACK VIEW', img: prod.views.back });
                    if (prod.views?.top) prodRefs.push({ type: 'TOP VIEW', img: prod.views.top });
                } else {
                    const sideImg = prod.views?.left || prod.views?.right;
                    if (sideImg) prodRefs.push({ type: 'SIDE VIEW', img: sideImg });
                }

                // Fallback to master if no specific views
                if (prodRefs.length === 0 && prod.masterImage) {
                    prodRefs.push({ type: 'PRIMARY', img: prod.masterImage });
                }

                // PARALLEL loading of all product reference images
                const refDataArray = await Promise.all(
                    prodRefs.map(ref => safeGetImageData(ref.img).then(data => ({ ref, data })))
                );

                for (const { ref, data: imgData } of refDataArray) {
                    if (imgData) {
                        const refLabel = `MASTER VISUAL: ${prod.name.toUpperCase()} ${ref.type}`;
                        // STRONGER RACCORD FOR PROPS
                        parts.push({ text: `[${refLabel}]: AUTHORITATIVE visual anchor for ${prod.name} (PROP RACCORD). Match the design, colors, material, and branding from this image EXACTLY. Maintain consistent scale relative to the character.` });
                        parts.push(createInlineData(imgData.data, imgData.mimeType));
                        referencePreamble += `(PROP CONTINUITY: Match ${refLabel}) `;
                    }
                }
            }

            // 5e. CONTINUITY ANCHOR FROM PREVIOUS SHOT
            // ═══════════════════════════════════════════════════════════════
            // IMPORTANT: When scenes are in the SAME GROUP with environment lock,
            // do NOT inject previous scene image — it causes the model to clone
            // the exact same composition. Environment consistency is already
            // handled by Location Lock text + Concept Image.
            // Only inject for CROSS-GROUP transitions or when no environment ref exists.
            // ═══════════════════════════════════════════════════════════════
            const hasEnvironmentLock = sceneToUpdate.groupId && continuityInstruction.length > 0;

            if (isContinuityMode && currentSceneIndex > 0 && !sceneToUpdate.referenceImage) {
                const prevSceneWithImage = (currentState.scenes || [])
                    .slice(0, currentSceneIndex)
                    .reverse()
                    .find(s => s.generatedImage && !(s as any).dopFailed);

                const isSameGroup = prevSceneWithImage && prevSceneWithImage.groupId === sceneToUpdate.groupId;
                const isImmediate = prevSceneWithImage && (parseInt(sceneToUpdate.sceneNumber) - parseInt(prevSceneWithImage.sceneNumber) <= 2);

                if (prevSceneWithImage?.generatedImage && (isSameGroup || isImmediate)) {
                    // SAME GROUP + has environment lock → SKIP image injection to prevent composition cloning
                    if (isSameGroup && hasEnvironmentLock) {
                        console.log(`[ImageGen] 🎬 SKIP continuity image injection — same group "${sceneToUpdate.groupId}" already has environment lock. This allows camera angle variety.`);
                    } else {
                        // CROSS-GROUP or no environment lock → inject for visual continuity
                        const imgData = await safeGetImageData(prevSceneWithImage.generatedImage);
                        if (imgData) {
                            const wasPrevShotEmpty = (prevSceneWithImage.characterIds?.length || 0) === 0;
                            const charReturnWarning = wasPrevShotEmpty ? "!!! NOTICE !!! The previous shot was a background-only view. The current shot contains characters; do NOT let this reference suppress their appearance or identity." : "";

                            const isZoomingIn = (anglePrompt.includes('CLOSE') || anglePrompt.includes('CU')) && !prevSceneWithImage.cameraAngleOverride?.includes('CLOSE');
                            const anchorLabel = isZoomingIn ? "ZOOM_IN_ANCHOR" : "CONTINUITY_ANCHOR";

                            const skippedFailedNote = currentSceneIndex - currentState.scenes.indexOf(prevSceneWithImage) > 1
                                ? `(Skipped failed scene - using Scene ${prevSceneWithImage.sceneNumber} as reference instead)`
                                : '';

                            parts.push({
                                text: `[${anchorLabel}]: CONTINUITY REFERENCE (SELECTIVE). ${skippedFailedNote} ${charReturnWarning}
USE FROM THIS REFERENCE:
1. COLOR GRADING: Match the color palette and overall tone
2. LIGHTING QUALITY: Same light intensity, shadow softness, color temperature
3. ENVIRONMENT MATERIALS: Same wall textures, floor type, furniture style

!!! DO NOT COPY FROM THIS REFERENCE !!!:
- Camera angle, position, or framing — USE THE CAMERA INSTRUCTION IN THIS PROMPT INSTEAD
- Composition or subject placement — COMPOSE FRESH based on the scene description

The NEW scene has its OWN camera angle and composition as described in the prompt. Frame it freshly.` });

                            parts.push(createInlineData(imgData.data, imgData.mimeType));

                            if (skippedFailedNote) {
                                console.log(`[ImageGen] ⚠️ Skipped failed scene, using Scene ${prevSceneWithImage.sceneNumber} as continuity ref`);
                            }
                        }
                    }
                } else if (!prevSceneWithImage) {
                    console.log('[ImageGen] 📍 No valid previous scene - generating as new group (character/environment refs only)');
                }
            }

            // 5e. EXPLICIT PRODUCT/PROP REFERENCE (User-defined Override)
            if (sceneToUpdate.referenceImage) {
                const imgData = await safeGetImageData(sceneToUpdate.referenceImage);
                if (imgData) {
                    const focus = sceneToUpdate.referenceImageDescription || 'props and environment';
                    parts.push({
                        text: `[AUTHORITATIVE_VISUAL_REFERENCE]: 
STEP 1: ANALYZE this image deeply. Identify the key visual attributes of the ${focus} (Material, Texture, Color Palette, Lighting Style, Design details).
STEP 2: GENERATE the new scene by strictly applying these identified attributes.
Match the ${focus} EXACTLY as shown in this reference.
IGNORE any prior text descriptions if they conflict with this visual DNA.` });
                    parts.push(createInlineData(imgData.data, imgData.mimeType));
                    // Add to top of parts if it's really important? No, index-wise handles it.
                }
            }

            // 5f. IDENTITY REINFORCEMENT - DISABLED (Was Sandwich Pattern)
            // Sandwich was sending face/body TWICE which doubled reference count
            // Research: Gemini weighs FIRST references most, duplicates waste tokens
            // 2 chars: 8 refs → 4 refs (50% reduction)
            // Speed improvement: ~10-15s per generation
            console.log(`[ImageGen] ✅ Sandwich disabled - using single-pass references only`);

            // (Base Image moved to start)
            if (continuityInstruction) {
                finalImagePrompt = `${continuityInstruction.trim()} ${finalImagePrompt}`;
            }

            // --- REFERENCE LIMIT VALIDATION (Gemini 3 Pro: Max 14 images) ---
            const refImageCount = parts.filter((p: any) => p.inlineData).length;
            if (refImageCount > 14) {
                console.warn(`[ImageGen] ⚠️ WARNING: ${refImageCount} reference images detected. Gemini 3 Pro supports max 14. Performance may degrade.`);
                if (addProductionLog) {
                    addProductionLog('dop', `⚠️ ${refImageCount} reference images (max 14)`, 'warning', 'ref_warning');
                }
            } else if (refImageCount > 0) {
                console.log(`[ImageGen] 📷 Using ${refImageCount} reference image(s)`);
                if (addProductionLog) {
                    addProductionLog('dop', `📷 Using ${refImageCount} reference image(s)`, 'info', 'ref_count');
                }
            }

            // --- LOG REFERENCE DETAILS TO DOP CHAT ---
            if (addProductionLog) {
                // Log previous scene reference
                if (currentState.scenes && currentState.scenes.length > 0) {
                    const prevSceneWithImage = (currentState.scenes || [])
                        .filter((s: any) => s.id !== sceneToUpdate.id && s.generatedImage)
                        .slice(-1)[0];
                    if (prevSceneWithImage) {
                        addProductionLog('dop', `🔗 Continuity from Scene ${prevSceneWithImage.sceneNumber || '?'}`, 'info', 'continuity_ref');
                    }
                }

                // Log character references
                if (sceneToUpdate.characterIds && sceneToUpdate.characterIds.length > 0) {
                    const charNames = sceneToUpdate.characterIds
                        .map((cid: string) => (currentState.characters || []).find((c: any) => c.id === cid)?.name || cid.slice(0, 6))
                        .join(', ');
                    addProductionLog('dop', `👤 Characters: ${charNames}`, 'info', 'char_ref');
                }

                // Log explicit reference image
                if (sceneToUpdate.referenceImage) {
                    addProductionLog('dop', `🖼️ Reference image attached`, 'info', 'explicit_ref');
                }
            }

            // --- 6. PROMPT NORMALIZATION (DOP Layer) ---
            // Optimize prompt for the specific model being used
            // Includes auto-translation from Vietnamese to English for non-Gemini models
            const modelToUse = currentState.imageModel || 'gemini-3-pro-image-preview';
            let promptToSend = finalImagePrompt;

            // TIMING: Log prep phase duration with breakdown
            const prepTime = Date.now() - startTime;
            const refCount = parts.filter((p: any) => p.inlineData).length;
            console.log(`[ImageGen] ⏱️ PREP completed in ${prepTime}ms (${refCount} refs loaded)`);
            console.log(`[ImageGen] ⏱️ Breakdown: If PREP > 5000ms, check console for '[ImageCache] 📥' fetches`);

            // --- DOP LEARNING: Apply suggested keywords from successful patterns ---
            // This runs in parallel and doesn't block (fire and forget with timeout)
            try {
                const suggestedKeywords = await Promise.race([
                    getSuggestedKeywords(modelToUse, 'scene'),
                    new Promise<string[]>((_, reject) => setTimeout(() => reject('timeout'), 500))
                ]).catch(() => [] as string[]);

                if (suggestedKeywords.length > 0) {
                    // Add keywords that aren't already in prompt
                    const promptLower = promptToSend.toLowerCase();
                    const newKeywords = suggestedKeywords.filter(kw =>
                        !promptLower.includes(kw.toLowerCase())
                    ).slice(0, 3); // Max 3 new keywords

                    if (newKeywords.length > 0) {
                        promptToSend = `${promptToSend} (${newKeywords.join(', ')})`;
                        console.log('[DOP Learning] 🧠 Applied keywords:', newKeywords);
                    }
                }
            } catch (e) {
                // Silent fail - learning is optional
            }

            // Debug: Check if model is correctly detected as gemini type
            const shouldNormalize = needsNormalization(modelToUse);
            console.log('[ImageGen] Model check:', modelToUse, '| Needs normalization:', shouldNormalize);

            if (!shouldNormalize && addProductionLog) {
                addProductionLog('dop', `🟢 ${modelToUse} hỗ trợ tiếng Việt - không cần dịch`, 'info', 'skip_normalize');
            }

            if (shouldNormalize) {
                // Check if Vietnamese is actually present
                const hasVietnamese = containsVietnamese(finalImagePrompt);

                if (hasVietnamese) {
                    // Vietnamese detected + model doesn't support it → need translation
                    // Use async AI translation for proper Vietnamese → English
                    if (userApiKey) {
                        console.log('[ImageGen] 🌐 Vietnamese detected, translating for', modelToUse);
                        const normalized = await normalizePromptAsync(finalImagePrompt, modelToUse, userApiKey, currentState.aspectRatio);
                        promptToSend = normalized.normalized;
                        console.log('[ImageGen] ✅ Translated:', normalized?.normalized?.substring(0, 100) + '...');
                    } else {
                        // No API key, use sync fallback (basic, may not translate well)
                        const normalized = normalizePrompt(finalImagePrompt, modelToUse, currentState.aspectRatio);
                        promptToSend = normalized.normalized;
                    }
                } else {
                    // No Vietnamese - prompt is already English, skip translation
                    console.log('[ImageGen] 🔵 Prompt already English, skip translation');
                    // promptToSend is already set to finalImagePrompt
                }
            } else {
                // Gemini native - Vietnamese supported, use full prompt
                console.log('[ImageGen] 🔵 Gemini prompt ready:', finalImagePrompt?.length || 0, 'chars');
            }

            // Record prompt in DOP Learning System - NON-BLOCKING (fire and forget)
            // This was causing 10-20s delay because generateEmbedding calls Gemini API
            let dopRecordId: string | null = null;
            const capturedSceneId = sceneId; // Capture for async callback
            if (userId && userApiKey) {
                // Fire and forget - don't await, don't block image generation
                recordPrompt(
                    userId,
                    finalImagePrompt,
                    promptToSend,
                    modelToUse,
                    'scene',
                    currentState.aspectRatio,
                    userApiKey
                ).then(id => {
                    if (id) {
                        console.log('[ImageGen] ✅ DOP recorded (async):', id);
                        // Store globally for fallback
                        (window as any).__lastDopRecordId = id;

                        // Update scene with dopRecordId so rating buttons work
                        updateStateAndRecord(s => ({
                            ...s,
                            scenes: s.scenes.map(sc => sc.id === capturedSceneId ? {
                                ...sc,
                                dopRecordId: id
                            } : sc)
                        }));
                        console.log('[ImageGen] 📊 Scene updated with dopRecordId for rating');
                    }
                }).catch(e => {
                    console.error('[ImageGen] ❌ DOP recording failed (async):', e);
                });

                console.log('[ImageGen] 🔄 DOP recording started (non-blocking)');
            } else {
                console.warn('[ImageGen] ⚠️ DOP skipped - missing userId:', !!userId, 'or apiKey:', !!userApiKey);
            }

            // --- LOG REFERENCE SUMMARY TO DOP CHAT (right before generation) ---
            // refImageCount already declared above at line 1007
            if (addProductionLog && refImageCount > 0) {
                addProductionLog('dop', `📷 Using ${refImageCount} reference image(s) for generation`, 'info', 'ref_summary');

                // Log character names if any
                if (sceneToUpdate.characterIds && sceneToUpdate.characterIds.length > 0) {
                    const allCharacters = currentState.characters || [];
                    const charNames = sceneToUpdate.characterIds
                        .map((cid: string) => allCharacters.find((c: any) => c.id === cid)?.name || 'Unknown')
                        .filter((n: string) => n !== 'Unknown')
                        .join(', ');
                    if (charNames) {
                        addProductionLog('dop', `👤 Characters: ${charNames}`, 'info', 'char_summary');
                    }
                }
            }

            // TIMING: Start API call
            const apiStartTime = Date.now();

            // DEBUG: Full prompt capture for quality diagnosis
            console.log('[ImageGen] 📋 ═══════════ FULL PROMPT START ═══════════');
            console.log(promptToSend);
            console.log('[ImageGen] 📋 ═══════════ FULL PROMPT END ═══════════');
            console.log(`[ImageGen] 📋 Prompt length: ${promptToSend.length} chars`);
            console.log(`[ImageGen] 📋 Parts breakdown:`, parts.map((p: any, i: number) =>
                p.inlineData ? `[${i}] IMAGE (${p.inlineData.mimeType})` : `[${i}] TEXT: ${(p.text || '').substring(0, 80)}...`
            ));

            const { imageUrl: rawImageUrl, mediaId } = await callAIImageAPI(
                promptToSend,
                userApiKey,
                modelToUse,
                currentState.aspectRatio,
                supportsVisualRefs ? parts : [], // FIXED: Was hardcoded to isHighRes (Pro only) — now sends refs for ALL models that support subjects (including Flash Image)
                currentState.resolution || '1K',
                { domain: currentState.gommoDomain || '', accessToken: currentState.gommoAccessToken || '' }
            );

            let imageUrl = rawImageUrl;
            let variants: string[] = [];

            // [MJ FIX] Detect Midjourney grid and split into 4 images
            if (isGridModel(modelToUse) && (rawImageUrl.startsWith('data:image') || rawImageUrl.startsWith('blob:'))) {
                try {
                    console.log('[ImageGen] 🧩 Midjourney grid detected, splitting...');
                    variants = await splitImageGrid(rawImageUrl);
                    if (variants.length === 4) {
                        imageUrl = variants[0]; // Use first one as default
                        console.log('[ImageGen] ✅ Grid split successful. Using variant 1.');
                    }
                } catch (e) {
                    console.error('[ImageGen] ❌ Failed to split Midjourney grid:', e);
                }
            }

            // TIMING: Log API call duration
            const apiTime = Date.now() - apiStartTime;
            const totalTime = Date.now() - startTime;
            console.log(`[ImageGen] ⏱️ API call: ${apiTime}ms | TOTAL: ${totalTime}ms`);

            // Calculate estimated prompt tokens (rough: ~4 chars per token)
            const estimatedTokens = Math.ceil(promptToSend.length / 4);
            console.log(`[ImageGen] 📊 Stats: Provider=${promptProvider}, EstTokens=${estimatedTokens}, Prompt=${promptToSend.length} chars`);

            // Auto-approve in DOP Learning if generation succeeded (NON-BLOCKING)
            // DISABLED: Only learn from explicit user rating/keeping.
            // If we auto-approve everything, we learn garbage.
            /* 
            if (dopRecordId && imageUrl) {
                // Fire and forget - don't block on DOP approval
                approvePrompt(dopRecordId, {
                    overall: 0.8, // Assume good quality if generation succeeded
                    match: 0.8
                }).then(() => {
                    console.log('[ImageGen] ✅ DOP approved (async):', dopRecordId);
                }).catch(e => {
                    console.warn('[ImageGen] DOP approval failed (async):', e);
                });
            }
            */

            updateStateAndRecord(s => {
                const duration = Date.now() - startTime;
                const resolutionKey = (currentState.resolution || '1K') as '1K' | '2K' | '4K';
                const currentStats = s.usageStats || { '1K': 0, '2K': 0, '4K': 0, total: 0 };
                const newCount = (currentStats[resolutionKey] || 0) + 1;

                const updatedStats = {
                    ...currentStats,
                    [resolutionKey]: newCount,
                    total: (currentStats.total || 0) + 1,
                    scenes: (currentStats.scenes || 0) + 1,
                    // Provider breakdown
                    geminiImages: (currentStats.geminiImages || 0) + (promptProvider === 'gemini' ? 1 : 0),
                    gommoImages: (currentStats.gommoImages || 0) + (promptProvider === 'gommo' ? 1 : 0),
                    estimatedPromptTokens: (currentStats.estimatedPromptTokens || 0) + estimatedTokens,
                    lastGeneratedAt: new Date().toISOString()
                };

                // Sync to Supabase if userId is present
                if (userId) {
                    syncUserStatsToCloud(userId, updatedStats);

                    // Track in GLOBAL stats (persists across projects)
                    incrementGlobalStats(userId, {
                        images: 1,
                        scenes: 1,
                        gemini: promptProvider === 'gemini' ? 1 : 0,
                        gommo: promptProvider === 'gommo' ? 1 : 0,
                        resolution1K: resolutionKey === '1K' ? 1 : 0,
                        resolution2K: resolutionKey === '2K' ? 1 : 0,
                        resolution4K: resolutionKey === '4K' ? 1 : 0,
                    });

                    // Record image to history
                    recordGeneratedImage(userId, {
                        projectId: currentState.projectName || 'unknown',
                        imageUrl: imageUrl,
                        generationType: 'scene',
                        sceneId: sceneId,
                        prompt: promptToSend,
                        modelId: modelToUse,
                        modelType: promptProvider,
                        aspectRatio: currentState.aspectRatio,
                        resolution: resolutionKey,
                    });
                }

                return {
                    ...s,
                    totalGenerationTime: (s.totalGenerationTime || 0) + duration,
                    scenes: s.scenes.map(sc => sc.id === sceneId ? {
                        ...sc,
                        generationDuration: duration,
                        generationStartTime: undefined,
                        ...(fromManual ? { endFrameImage: imageUrl } : { generatedImage: imageUrl }),
                        generatedByModel: currentState.imageModel, // Track which model generated this
                        mediaId: fromManual ? sc.mediaId : (mediaId || sc.mediaId),
                        isGenerating: false,
                        error: null,
                        // Store all 4 variants in editHistory for easy swapping
                        editHistory: variants.length > 0 ? [
                            ... (sc.editHistory || []),
                            ...variants.map((v, idx) => ({
                                id: `variant_${Date.now()}_${idx}`,
                                image: v,
                                prompt: `Midjourney Variant ${idx + 1}: ${finalImagePrompt}`
                            }))
                        ] : sc.editHistory,
                        // Use local dopRecordId or fallback to global (async DOP recording updates global)
                        dopRecordId: dopRecordId || (window as any).__lastDopRecordId || sc.dopRecordId
                    } : sc),
                    usageStats: updatedStats
                };
            });

            // Add to session gallery
            if (addToGallery) {
                if (variants.length > 0) {
                    // Add all variants to gallery so user can pick
                    variants.forEach((v, idx) => {
                        addToGallery(v, fromManual ? 'end-frame' : 'scene', `[Variant ${idx + 1}] ${finalImagePrompt}`, sceneId);
                    });
                } else {
                    addToGallery(imageUrl, fromManual ? 'end-frame' : 'scene', finalImagePrompt, sceneId);
                }
            }

            // === DIRECTOR BRAIN LEARNING ===
            // Record this generation for the evolving director memory
            try {
                const directorMemory = loadDirectorMemory();
                const activeDirectorId = currentState.activeDirectorId || 'default';
                const activeDirectorName = (() => {
                    const allDirectors = Object.values(DIRECTOR_PRESETS).flat();
                    const customDirectors = currentState.customDirectors || [];
                    const found = [...allDirectors, ...customDirectors].find(d => d.id === activeDirectorId);
                    return found?.name || 'Custom';
                })();

                const updatedMemory = recordDirectorGeneration(
                    directorMemory,
                    sceneId,
                    sceneToUpdate.contextDescription || '',
                    activeDirectorId,
                    activeDirectorName,
                    currentState.globalStylePrompt || '',
                    currentState.customMetaTokens || ''
                );
                saveDirectorMemory(updatedMemory, userId);
                console.log('[DirectorBrain] 🎬 Recorded generation. Total:', updatedMemory.totalGenerations);
            } catch (brainErr) {
                console.warn('[DirectorBrain] Failed to record generation:', brainErr);
            }

        } catch (error: any) {
            console.error("Image generation failed:", error);
            console.error("Full Error Details:", JSON.stringify(error, Object.getOwnPropertyNames(error)));

            // [Fix] STOP batch if we hit a rate limit, fatal credential error, or auth failure
            const errorMessage = error.message || "";
            const errorLower = errorMessage.toLowerCase();

            const isRateLimit = errorMessage.includes("429") ||
                errorLower.includes("quota") ||
                errorLower.includes("exhausted") ||
                errorLower.includes("limit");

            const isFatalAuth = errorLower.includes("api key") ||
                errorLower.includes("credentials") ||
                errorLower.includes("invalid") ||
                errorLower.includes("not found") ||
                errorLower.includes("permission");

            const isGommoError = errorLower.includes("gommo error");

            if (isRateLimit || isFatalAuth || isGommoError) {
                console.warn("[ImageGen] 🛑 Fatal API or Auth error detected. Stopping batch generation.");
                stopRef.current = true;
                setIsStopping(true);
            }

            updateStateAndRecord(s => ({
                ...s,
                scenes: s.scenes.map(sc => sc.id === sceneId ? {
                    ...sc,
                    isGenerating: false,
                    generationStartTime: undefined,
                    error: isRateLimit ? "Tạm thời hết hạn mức (Rate Limit). Vui lòng thử lại sau hoặc đổi API Key." : (error as Error).message
                } : sc)
            }));
        }
    }, [stateRef, userApiKey, updateStateAndRecord, setApiKeyModalOpen, userId]);

    const generateGroupConcept = useCallback(async (groupName: string, groupDescription: string, styleOverride?: string, customStyleOverride?: string) => {
        const currentState = stateRef.current;
        const apiKey = userApiKey || (process.env as any).API_KEY;

        if (!apiKey) {
            setApiKeyModalOpen(true);
            return null;
        }

        try {
            let styleInstruction = '';
            const effectiveStylePrompt = styleOverride || currentState.stylePrompt;
            const effectiveCustomStyle = styleOverride ? customStyleOverride : currentState.customStyleInstruction;

            if (effectiveStylePrompt === 'custom') {
                styleInstruction = effectiveCustomStyle || '';
            } else {
                const selectedStyle = GLOBAL_STYLES.find(s => s.value === effectiveStylePrompt);
                styleInstruction = selectedStyle ? selectedStyle.prompt : '';
            }

            const activePreset = getPresetById(currentState.activeScriptPreset, currentState.customScriptPresets);
            const metaTokens = currentState.customMetaTokens || DEFAULT_META_TOKENS[activePreset?.category || 'custom'] || DEFAULT_META_TOKENS['custom'];

            // Enhanced concept art prompt with specific artistic keywords
            const conceptPrompt = `PROFESSIONAL ENVIRONMENT CONCEPT ART: Location "${groupName}". 
            DESCRIPTION: ${groupDescription}. 
            STYLE: ${styleInstruction} ${metaTokens}. 
            COMPOSITION: Master shot, architectural visualization, cinematic wide angle, high-level set design, matte painting, Unreal Engine 5 render style. 
            MANDATORY: Focus on spatial layout, atmospheric lighting, and materials (wood, stone, metal). 
            !!! ABSOLUTELY NO PEOPLE, NO HUMANS, NO CHARACTERS, NO FACES !!! focus purely on the empty world and set design.`.trim();

            const { imageUrl } = await callAIImageAPI(
                conceptPrompt,
                userApiKey,
                currentState.imageModel || 'gemini-3-pro-image-preview',
                currentState.aspectRatio,
                [], // No parts for concept art
                currentState.resolution || '1K',
                { domain: currentState.gommoDomain || '', accessToken: currentState.gommoAccessToken || '' }
            );

            if (imageUrl) {
                // Increment Usage Stats
                updateStateAndRecord(s => {
                    const resolutionKey = (currentState.resolution || '1K') as '1K' | '2K' | '4K';
                    const currentStats = s.usageStats || { '1K': 0, '2K': 0, '4K': 0, total: 0 };

                    const updatedStats = {
                        ...currentStats,
                        [resolutionKey]: (currentStats[resolutionKey] || 0) + 1,
                        total: (currentStats.total || 0) + 1,
                        concepts: (currentStats.concepts || 0) + 1,
                        lastGeneratedAt: new Date().toISOString()
                    };

                    if (userId) {
                        syncUserStatsToCloud(userId, updatedStats);
                    }

                    return {
                        ...s,
                        usageStats: updatedStats
                    };
                });

                if (addToGallery) {
                    addToGallery(imageUrl, 'concept', conceptPrompt, groupName);
                }
            }

            return imageUrl;
        } catch (error) {
            console.error("Concept generation failed:", error);
            return null;
        }
    }, [stateRef, userApiKey, setApiKeyModalOpen, userId]);

    // specificSceneIds: Optional list of specific IDs to regenerate
    // referenceMap: Optional mapping of sceneId -> sourceImageURL for DNA syncing
    // baseImageMap: Optional mapping of sceneId -> baseImageURL for Img2Img editing from a specific source
    const handleGenerateAllImages = useCallback(async (specificSceneIds?: string[], referenceMap?: { [key: string]: string }, baseImageMap?: { [key: string]: string }) => {
        console.log('[BatchGen] handleGenerateAllImages called', { specificSceneIds, hasReferenceMap: !!referenceMap, hasBaseImageMap: !!baseImageMap });

        const allScenesToGenerate = specificSceneIds
            ? stateRef.current.scenes.filter(s => specificSceneIds.includes(s.id))
            : stateRef.current.scenes.filter(s => !s.generatedImage && s.contextDescription);

        // Generation Lock: Filter out scenes that are already being generated
        const scenesToGenerate = allScenesToGenerate.filter(scene => {
            if (generatingSceneIdsRef.current.has(scene.id)) {
                console.warn(`[BatchGen] ⏸️ Scene ${scene.sceneNumber} (${scene.id}) already generating, skipping duplicate request`);
                return false;
            }
            return true;
        });

        // Mark all scenes as generating
        scenesToGenerate.forEach(scene => generatingSceneIdsRef.current.add(scene.id));

        console.log('[BatchGen] Scenes to generate:', scenesToGenerate.length, '(filtered from', allScenesToGenerate.length, ')');

        if (scenesToGenerate.length === 0) {
            console.log('[BatchGen] No scenes to generate (all duplicates or empty), returning');
            return; // Don't show alert if we filtered out duplicates
        }

        // PRE-WARM CACHE: Load all character/product reference images upfront
        // This significantly speeds up first image generation
        const currentState = stateRef.current;
        const allRefImages: string[] = [];

        // Collect character images
        (currentState.characters || []).forEach(char => {
            if (char.masterImage) allRefImages.push(char.masterImage);
            if (char.faceImage) allRefImages.push(char.faceImage);
            if (char.bodyImage && char.bodyImage !== char.masterImage) allRefImages.push(char.bodyImage);
        });

        // Collect product images
        (currentState.products || []).forEach(prod => {
            if (prod.image) allRefImages.push(prod.image);
        });

        // Collect custom style and DNA images
        if (currentState.customStyleImage) allRefImages.push(currentState.customStyleImage);

        // Collect group concept images
        currentState.sceneGroups?.forEach(g => {
            if (g.conceptImage) allRefImages.push(g.conceptImage);
        });

        // Pre-warm in background (don't await, just start loading)
        if (allRefImages.length > 0) {
            console.log(`[BatchGen] 🔥 Pre-warming cache with ${allRefImages.length} reference images...`);
            preWarmImageCache(allRefImages).then(count => {
                console.log(`[BatchGen] ✅ Cache pre-warmed: ${count} images ready`);
            });
        }

        setIsBatchGenerating(true);
        setIsStopping(false);
        stopRef.current = false;

        console.log('[BatchGen] Starting batch generation...');
        const batchStartTime = Date.now();
        setAgentState('director', 'thinking', 'Đang lập kế hoạch sản xuất cho các phân cảnh...');
        setAgentState('dop', 'idle', '');

        try {
            // KEY FRAME STRATEGY: Generate Key Frames FIRST within each group
            // This ensures hero shots are available as references for other scenes
            const sortedScenes = [...scenesToGenerate].sort((a, b) => {
                // Key frames first
                if (a.isKeyFrame && !b.isKeyFrame) return -1;
                if (!a.isKeyFrame && b.isKeyFrame) return 1;
                // Then by scene number
                return parseInt(a.sceneNumber) - parseInt(b.sceneNumber);
            });

            const keyFrameCount = sortedScenes.filter(s => s.isKeyFrame).length;
            if (keyFrameCount > 0) {
                console.log(`[BatchGen] ⭐ Key Frame Strategy: ${keyFrameCount} key frames will be generated first`);
            }

            for (let i = 0; i < sortedScenes.length; i++) {
                const scene = sortedScenes[i];
                if (stopRef.current) break;

                setAgentState('director', 'speaking', `Đang chỉ đạo Phân cảnh ${scene.sceneNumber}...`);

                // STORYBOARD MODE: Find cascade reference from same group for visual consistency
                const cascadeRef = findCascadeReference(scene, stateRef.current);

                // Check if this scene has a specific DNA reference image (from Reference Map OR Scene Attributes)
                // Priority: explicit referenceMap > scene.referenceImage > cascadeReference
                const dnaReference = (referenceMap && referenceMap[scene.id]) || scene.referenceImage || cascadeRef || undefined;

                // Check if scene ALREADY has an image -> Treat as Base Image for Editing
                // PRIORITIZE explicitly passed baseImageMap
                const existingBaseImage = (baseImageMap && baseImageMap[scene.id]) || scene.generatedImage || undefined;

                const result = await performImageGeneration(scene.id, undefined, false, dnaReference, existingBaseImage);

                if (result === 'critical_error') {
                    console.warn(`[BatchGen] ⚠️ CRITICAL DOP ERROR in Scene ${scene.sceneNumber}. Marking as unfixable but CONTINUING batch.`);
                    // We do NOT break here anymore, per user request.
                    // The scene is already marked as error in state by performImageGeneration.
                }

                setAgentState('director', 'success', `Đã xử lý xong Phân cảnh ${scene.sceneNumber}.`);


                // Get the newly generated image
                const updatedState = stateRef.current;
                const updatedScene = updatedState.scenes.find(s => s.id === scene.id);
                const currentImage = updatedScene?.generatedImage;

                // V6.1_local: Smart DOP - Score-based validation (replaces binary + Decision Agent)
                // Validates visual continuity with previous scene using scoring 1-10
                if (isDOPEnabled && validateRaccordWithVision && currentImage && userApiKey) {
                    const currentSceneIndex = updatedState.scenes.findIndex(s => s.id === scene.id);
                    const prevScene = currentSceneIndex > 0 ? updatedState.scenes[currentSceneIndex - 1] : null;

                    if (prevScene?.generatedImage) {
                        setAgentState('dop', 'thinking', 'Đang kiểm tra Raccord...');
                        console.log('[DOP V6.1] Validating raccord...');

                        // Show checking status
                        updateStateAndRecord(s => ({
                            ...s,
                            scenes: s.scenes.map(sc => sc.id === scene.id ? {
                                ...sc,
                                error: '🎬 DOP đang kiểm tra...'
                            } : sc)
                        }));

                        let lastValidation = await validateRaccordWithVision(
                            currentImage,
                            prevScene.generatedImage,
                            updatedScene!,
                            prevScene,
                            userApiKey
                        );

                        const score = (lastValidation as any).score || (lastValidation.isValid ? 8 : 3);
                        console.log(`[DOP V6.1] Score: ${score}/10, isValid: ${lastValidation.isValid}`);

                        // V6.1_local: SCORE-BASED DECISIONS (no Decision Agent needed)
                        if (score >= 7) {
                            // AUTO-PASS: Great raccord
                            console.log('[DOP V6.1] Score ≥7 → AUTO PASS');
                            updateStateAndRecord(s => ({
                                ...s,
                                scenes: s.scenes.map(sc => sc.id === scene.id ? {
                                    ...sc,
                                    error: null,
                                    dopFailed: false
                                } : sc)
                            }));
                            setAgentState('dop', 'success', `Cảnh ${scene.sceneNumber} raccord OK! (${score}/10)`);
                            if (addProductionLog) {
                                addProductionLog('dop', `✅ Cảnh ${scene.sceneNumber} raccord score: ${score}/10`, 'success');
                            }

                        } else if (score >= 4) {
                            // SOFT-PASS: Accept with warning, no retry
                            console.log(`[DOP V6.1] Score ${score} (4-6) → SOFT PASS + warning`);
                            const issueText = lastValidation.errors.map(e => e.description).join('; ');
                            updateStateAndRecord(s => ({
                                ...s,
                                scenes: s.scenes.map(sc => sc.id === scene.id ? {
                                    ...sc,
                                    error: `ℹ️ Raccord ${score}/10: ${issueText || 'Minor differences'}`,
                                    dopFailed: false
                                } : sc)
                            }));
                            setAgentState('dop', 'idle', `Cảnh ${scene.sceneNumber}: ${score}/10 - chấp nhận`);
                            if (addProductionLog) {
                                addProductionLog('dop', `⚠️ Cảnh ${scene.sceneNumber} raccord ${score}/10: ${issueText || 'Minor issues'} - chấp nhận`, 'warning');
                            }

                        } else {
                            // HARD-FAIL: Score < 4 → Retry 1 time (no Decision Agent)
                            console.log(`[DOP V6.1] Score ${score} (<4) → RETRY`);
                            if (addProductionLog) {
                                addProductionLog('dop', `🔄 Cảnh ${scene.sceneNumber} raccord ${score}/10 - thử lại...`, 'warning');
                            }

                            // Check stop signal
                            if (!stopRef.current) {
                                setAgentState('dop', 'speaking', `Raccord ${score}/10 - Đang thử lại...`);

                                // Clear bad image and retry with correction
                                updateStateAndRecord(s => ({
                                    ...s,
                                    scenes: s.scenes.map(sc => sc.id === scene.id ? {
                                        ...sc,
                                        generatedImage: null,
                                        error: `🔄 DOP Retry: Score ${score}/10`
                                    } : sc)
                                }));

                                await new Promise(r => setTimeout(r, 500));

                                // Build retry correction from validation response
                                const correctionPrompt = lastValidation.correctionPrompt || '';
                                const retryBoost = '!!! CRITICAL: Match the EXACT character from the reference. Same face, same outfit, same style. !!!';
                                const retryPrompt = `${retryBoost} ${correctionPrompt}`.trim() || undefined;

                                console.log('[DOP V6.1] Retrying with correction:', correctionPrompt?.substring(0, 100) || 'identity boost');

                                // Retry with previous scene as reference
                                await performImageGeneration(scene.id, retryPrompt, false, prevScene.generatedImage, undefined);

                                // Re-validate
                                const reUpdatedState = stateRef.current;
                                const reUpdatedScene = reUpdatedState.scenes.find(s => s.id === scene.id);
                                const newImage = reUpdatedScene?.generatedImage;

                                if (newImage) {
                                    const reValidation = await validateRaccordWithVision(
                                        newImage,
                                        prevScene.generatedImage,
                                        reUpdatedScene!,
                                        prevScene,
                                        userApiKey
                                    );
                                    const newScore = (reValidation as any).score || (reValidation.isValid ? 8 : 3);
                                    console.log(`[DOP V6.1] Retry score: ${newScore}/10`);

                                    if (newScore >= 4) {
                                        // Retry succeeded
                                        updateStateAndRecord(s => ({
                                            ...s,
                                            scenes: s.scenes.map(sc => sc.id === scene.id ? {
                                                ...sc,
                                                error: newScore >= 7 ? null : `ℹ️ Raccord ${newScore}/10 (sau retry)`,
                                                dopFailed: false
                                            } : sc)
                                        }));
                                        setAgentState('dop', 'success', `Cảnh ${scene.sceneNumber} OK sau retry! (${newScore}/10)`);
                                        if (addProductionLog) {
                                            addProductionLog('dop', `✅ Cảnh ${scene.sceneNumber} OK sau retry: ${newScore}/10`, 'success');
                                        }
                                    } else {
                                        // Still failed after retry — mark for manual review
                                        updateStateAndRecord(s => ({
                                            ...s,
                                            scenes: s.scenes.map(sc => sc.id === scene.id ? {
                                                ...sc,
                                                error: `⚠️ Raccord ${newScore}/10 sau retry - cần review`,
                                                dopFailed: true
                                            } : sc)
                                        }));
                                        setAgentState('dop', 'error', `Cảnh ${scene.sceneNumber}: ${newScore}/10 - cần review`);
                                        if (addProductionLog) {
                                            addProductionLog('dop', `⚠️ Cảnh ${scene.sceneNumber} vẫn ${newScore}/10 sau retry - tiếp tục`, 'warning');
                                        }
                                    }
                                } else {
                                    console.warn('[DOP V6.1] Retry failed to produce image');
                                    setAgentState('dop', 'error', `Retry thất bại`);
                                }
                            }
                        }
                    }
                }

                const imageDelay = state.generationConfig?.imageDelay || 500;
                await new Promise(r => setTimeout(r, imageDelay));
            }
        } catch (e) {
            console.error('[BatchGen] Generation interrupted:', e);
            setAgentState('director', 'error', 'Có lỗi xảy ra khi tạo ảnh.');
        } finally {
            // Generation Lock Cleanup: Remove all scene IDs that were being generated
            scenesToGenerate.forEach(scene => generatingSceneIdsRef.current.delete(scene.id));
            console.log('[BatchGen] Cleaned up generation lock for', scenesToGenerate.length, 'scenes');

            setIsBatchGenerating(false);
            setIsStopping(false);
            setAgentState('dop', 'idle', '');

            if (!stopRef.current) {
                const batchDuration = Date.now() - batchStartTime;
                const seconds = Math.floor(batchDuration / 1000);
                const timeStr = seconds > 60 ? `${Math.floor(seconds / 60)}m ${seconds % 60}s` : `${seconds}s`;

                setAgentState('director', 'success', `Đã hoàn thành! Tổng thời gian: ${timeStr}`);
                if (addProductionLog) {
                    addProductionLog('director', `Production hoàn tất. Thời gian thực thi: ${timeStr}`, 'success');
                }
            } else {
                setAgentState('director', 'idle', 'Đã dừng production.');
            }
        }
    }, [state.scenes, performImageGeneration, isDOPEnabled, validateRaccordWithVision, userApiKey, stateRef, updateStateAndRecord, setAgentState]);


    return {
        isBatchGenerating,
        isStopping,
        performImageGeneration,
        generateGroupConcept,
        handleGenerateAllImages,
        stopBatchGeneration
    };
}
