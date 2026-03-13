import { useCallback } from 'react';
import { ProjectState, Scene, Product } from '../types';

export interface RaccordInsight {
    type: 'prop' | 'environment' | 'character' | 'flow';
    severity: 'info' | 'warning' | 'critical';
    message: string;
    suggestion?: string;
    affectedIds?: string[];
}

// DOP Decision Agent Types
export interface DopError {
    type: string;
    description: string;
}

export interface DecisionResult {
    action: 'retry' | 'skip' | 'try_once';
    reason: string;
    enhancedPrompt?: string;
    confidence: number; // 0-1
}

// Error classification for credit optimization
const UNFIXABLE_KEYWORDS = [
    'face', 'identity', 'completely different', 'wrong person',
    'different character', 'unrecognizable', 'different face',
    'facial features', 'different human', 'another person'
];

const FIXABLE_ERROR_TYPES = ['prop', 'lighting', 'spatial', 'position'];

export function useDOPLogic(state: ProjectState) {

    /**
     * Analyzes continuity between a scene and its predecessor
     */
    const analyzeRaccord = useCallback((sceneId: string): RaccordInsight[] => {
        const insights: RaccordInsight[] = [];
        const scenes = state.scenes;
        const currentIndex = scenes.findIndex(s => s.id === sceneId);

        if (currentIndex <= 0) return insights; // No predecessor to compare with

        const currentScene = scenes[currentIndex];
        const prevScene = scenes[currentIndex - 1];

        // 1. PROJECT/LOCATION CONTINUITY
        if (currentScene.groupId === prevScene.groupId) {
            // Same group: environment should be strictly consistent
            insights.push({
                type: 'environment',
                severity: 'info',
                message: 'Bối cảnh đồng bộ: Cả hai cảnh đều nằm trong cùng một khu vực.',
                suggestion: 'Đảm bảo các chi tiết nền như tranh treo tường, vị trí đồ nội thất không thay đổi.'
            });
        } else {
            // Transitioning groups
            insights.push({
                type: 'flow',
                severity: 'info',
                message: `Chuyển cảnh: Từ "${state.sceneGroups?.find(g => g.id === prevScene.groupId)?.name}" sang "${state.sceneGroups?.find(g => g.id === currentScene.groupId)?.name}".`,
                suggestion: 'Cần một cú máy rõ ràng để giới thiệu không gian mới.'
            });
        }

        // 2. PROP CONTINUITY (Raccord de Prop)
        const prevProps = prevScene.productIds || [];
        const currentProps = currentScene.productIds || [];

        // Find props that "disappeared"
        const disappearingProps = prevProps.filter(pId => !currentProps.includes(pId));
        if (disappearingProps.length > 0) {
            const propNames = disappearingProps.map(id => state.products.find(p => p.id === id)?.name || 'Đạo cụ');
            insights.push({
                type: 'prop',
                severity: 'warning',
                message: `Đạo cụ biến mất: ${propNames.join(', ')} xuất hiện ở cảnh trước nhưng không có ở cảnh này.`,
                suggestion: 'Nếu nhân vật vẫn đang cầm vật này, hãy nhấn thêm vào "Product IDs" của cảnh hiện tại.',
                affectedIds: disappearingProps
            });
        }

        // Find props that "suddenly appeared" (Prop Jump)
        const newlyAppearedProps = currentProps.filter(pId => !prevProps.includes(pId));
        if (newlyAppearedProps.length > 0) {
            const propNames = newlyAppearedProps.map(id => state.products.find(p => p.id === id)?.name || 'Đạo cụ');
            const prevContext = (prevScene.contextDescription || '').toLowerCase();
            const pickupAction = ['nhặt', 'lấy', 'cầm', 'pick up', 'take', 'grab', 'receive'].some(v => prevContext.includes(v));

            if (!pickupAction) {
                insights.push({
                    type: 'prop',
                    severity: 'critical',
                    message: `Đạo cụ "nhảy": ${propNames.join(', ')} bỗng dưng xuất hiện.`,
                    suggestion: 'Cảnh trước thiếu hành động nhân vật nhặt hoặc lấy vật này. Hãy thêm một cảnh "Mồi" hoặc sửa Script cảnh trước.',
                    affectedIds: newlyAppearedProps
                });
            }
        }

        // 3. CHARACTER CONTINUITY
        const prevChars = prevScene.characterIds || [];
        const currentChars = currentScene.characterIds || [];

        const charactersLeft = prevChars.filter(cId => !currentChars.includes(cId));
        if (charactersLeft.length > 0) {
            const charNames = charactersLeft.map(id => state.characters.find(c => c.id === id)?.name || 'Nhân vật');
            insights.push({
                type: 'character',
                severity: 'info',
                message: `${charNames.join(', ')} đã rời khỏi khung hình hoặc không còn là tiêu điểm.`,
            });
        }

        // 4. PHYSICAL STATE & ORIENTATION
        const prevAction = (prevScene.contextDescription || '').toLowerCase();
        const currentAction = (currentScene.contextDescription || '').toLowerCase();

        const states = ['ngồi', 'đứng', 'nằm', 'chạy', 'đi bộ', 'sitting', 'standing', 'lying', 'running', 'walking'];
        const prevState = states.find(s => prevAction.includes(s));
        const currentStateMatch = states.find(s => currentAction.includes(s));

        if (prevState && currentStateMatch && prevState !== currentStateMatch) {
            insights.push({
                type: 'flow',
                severity: 'info',
                message: `Thay đổi trạng thái: Nhân vật chuyển từ ${prevState} sang ${currentStateMatch}.`,
                suggestion: 'Hãy đảm bảo có một hành động chuyển đổi (transition action) mượt mà giữa hai trạng thái này.'
            });
        }

        return insights;
    }, [state.scenes, state.sceneGroups, state.products, state.characters]);

    /**
     * Suggests cinematic flow for the next scene
     */
    const suggestNextShot = useCallback((lastSceneId: string) => {
        const scene = state.scenes.find(s => s.id === lastSceneId);
        if (!scene) return null;

        const currentAngle = scene.cameraAngle?.toLowerCase() || scene.cameraAngleOverride?.toLowerCase() || '';

        const suggestions = [
            { label: 'Cận cảnh (Close-up)', angle: 'close-up', reason: 'Để nhấn mạnh cảm xúc hoặc chi tiết đạo cụ sau hành động trước.' },
            { label: 'Góc rộng (Wide Shot)', angle: 'wide-shot', reason: 'Để thiết lập lại không gian và vị trí nhân vật trong bối cảnh.' },
            { label: 'Điểm nhìn (POV)', angle: 'pov', reason: 'Cho người xem thấy chính xác những gì nhân vật đang nhìn (ví dụ: nhìn vào đạo cụ).' },
            { label: 'Góc nghiêng (OTS)', angle: 'over-the-shoulder', reason: 'Tạo chiều sâu và sự kết nối giữa nhân vật với đối tượng/vật thể.' },
            { label: 'Cảnh phản ứng (Reaction)', angle: 'medium-shot', reason: 'Ghi lại phản ứng của nhân vật ngay sau một sự kiện quan trọng.' }
        ];

        if (currentAngle.includes('wide')) {
            return {
                title: 'Lời khuyên từ DOP',
                action: 'Tiến gần hơn hoặc POV',
                recommendation: Math.random() > 0.5 ? suggestions[0] : suggestions[2]
            };
        }

        if (scene.productIds && scene.productIds.length > 0) {
            return {
                title: 'Lời khuyên từ DOP',
                action: 'Nhấn mạnh đạo cụ',
                recommendation: suggestions[2] // Suggest POV when props are involved
            };
        }

        return {
            title: 'Lời khuyên từ DOP',
            action: 'Thay đổi nhịp điệu',
            recommendation: suggestions[Math.floor(Math.random() * 2) + 1]
        };
    }, [state.scenes]);

    /**
    /**
     * Quick Win: Classify errors as fixable or unfixable
     * Saves credits by not retrying unfixable errors
     */
    const classifyErrors = useCallback((errors: DopError[]): {
        fixable: DopError[];
        unfixable: DopError[];
        decision: 'retry' | 'skip' | 'try_once';
    } => {
        const fixable: DopError[] = [];
        const unfixable: DopError[] = [];

        errors.forEach(e => {
            const isFixable = FIXABLE_ERROR_TYPES.includes(e.type) ||
                (!UNFIXABLE_KEYWORDS.some(k => e.description.toLowerCase().includes(k)) &&
                    !e.type.includes('identity') && !e.type.includes('face'));

            if (isFixable) fixable.push(e);
            else unfixable.push(e);
        });

        // Fail Fast Strategy:
        // If ANY unfixable error exists (e.g. Identity Mismatch), DO NOT RETRY.
        if (unfixable.length > 0) {
            return { fixable, unfixable, decision: 'skip' };
        } else if (fixable.length > 0) {
            return { fixable, unfixable, decision: 'retry' };
        }

        return { fixable, unfixable, decision: 'skip' };
    }, []);

    /**
     * V6.2_local: Smart DOP with Structured Output
     * Uses gemini-3-flash-preview + responseJsonSchema for guaranteed JSON parsing
     * Returns score 1-10 instead of binary isValid
     */
    const validateRaccordWithVision = useCallback(async (
        currentImage: string,
        prevImage: string,
        currentScene: Scene,
        prevScene: Scene,
        apiKey: string
    ): Promise<{
        isValid: boolean;
        score: number;
        errors: { type: string; description: string }[];
        correctionPrompt?: string;
        decision?: 'retry' | 'skip' | 'try_once';
    }> => {
        if (!apiKey || !currentImage || !prevImage) {
            return { isValid: true, score: 10, errors: [] };
        }

        try {
            const { GoogleGenAI } = await import('@google/genai');
            const ai = new GoogleGenAI({ apiKey: apiKey.trim() });

            // Build minimal context
            const prevChars = (prevScene.characterIds || []).map(id =>
                state.characters.find(c => c.id === id)?.name
            ).filter(Boolean);
            const currentChars = (currentScene.characterIds || []).map(id =>
                state.characters.find(c => c.id === id)?.name
            ).filter(Boolean);
            const sameLocation = prevScene.groupId === currentScene.groupId;
            const isMannequinMode = state.globalCharacterStyleId?.includes('mannequin');

            // V6.2_local: Concise scoring prompt (structured output handles format)
            const dopPrompt = `DOP Raccord Check. Rate visual continuity 1-10.

Characters expected: ${currentChars.join(', ') || 'Same as previous'}
${sameLocation ? 'SAME location.' : 'DIFFERENT location (transition OK).'}
${isMannequinMode ? 'MANNEQUIN MODE: humans must be plastic mannequins.' : ''}

SCORING GUIDE:
- 8-10: Same character, acceptable variations in angle/lighting. PASS.
- 5-7: Same character but noticeable outfit/prop differences. SOFT PASS.
- 3-4: Questionable - might be different person or major costume change.
- 1-2: Clearly different person or completely wrong scene. FAIL.

IMPORTANT: AI-generated images always have slight facial variations between frames. This is NORMAL and should score 7+. Only score low if it's clearly a DIFFERENT character (different gender, ethnicity, age, or completely different face structure).`;

            // V6.2_local: JSON Schema for Structured Output (guaranteed valid JSON)
            const raccordSchema = {
                type: 'object' as const,
                properties: {
                    score: {
                        type: 'integer' as const,
                        description: 'Raccord continuity score from 1 (completely different) to 10 (perfect match)'
                    },
                    issues: {
                        type: 'array' as const,
                        items: { type: 'string' as const },
                        description: 'Brief notes about any continuity issues found. Empty array if score >= 7.'
                    },
                    correctionPrompt: {
                        type: 'string' as const,
                        description: 'Instruction to fix issues if score < 5. Empty string if no fix needed.'
                    }
                },
                required: ['score', 'issues', 'correctionPrompt'] as const
            };

            // Prepare image parts
            const getImageData = async (img: string) => {
                if (img.startsWith('data:')) {
                    const [header, data] = img.split(',');
                    const mimeType = header.match(/:(.*?);/)?.[1] || 'image/jpeg';
                    return { data, mimeType };
                } else if (img.startsWith('http')) {
                    const response = await fetch(img);
                    const blob = await response.blob();
                    const data = await new Promise<string>((resolve, reject) => {
                        const reader = new FileReader();
                        reader.onloadend = () => resolve((reader.result as string).split(',')[1]);
                        reader.onerror = reject;
                        reader.readAsDataURL(blob);
                    });
                    return { data, mimeType: blob.type || 'image/jpeg' };
                }
                return null;
            };

            const prevImgData = await getImageData(prevImage);
            const currImgData = await getImageData(currentImage);

            if (!prevImgData || !currImgData) {
                console.warn('[DOP V6.2] Missing image data - FAIL-OPEN');
                return { isValid: true, score: 8, errors: [], decision: 'continue' as any };
            }

            // V6.2_local: Use gemini-3-flash-preview + Structured Output
            const response = await ai.models.generateContent({
                model: 'gemini-3-flash-preview', // V6.2: Upgraded from deprecated 2.0-flash-lite
                contents: [
                    { text: 'PREVIOUS SHOT:' },
                    { inlineData: { data: prevImgData.data, mimeType: prevImgData.mimeType } },
                    { text: 'CURRENT SHOT:' },
                    { inlineData: { data: currImgData.data, mimeType: currImgData.mimeType } },
                    { text: dopPrompt }
                ],
                config: {
                    // V6.2_local: Structured Output - guarantees valid JSON, no regex needed
                    responseMimeType: 'application/json',
                    responseJsonSchema: raccordSchema
                }
            });

            // V6.2_local: Structured output guarantees valid JSON - no try/catch parse needed
            const text = response.candidates?.[0]?.content?.parts?.[0]?.text || '{}';
            console.log('[DOP V6.2] Structured response:', text.substring(0, 300));

            const result = JSON.parse(text);
            const score = Math.min(10, Math.max(1, result.score || 5));

            console.log(`[DOP V6.2] Score: ${score}/10, Issues: ${result.issues?.length || 0}`);

            // Score-based decision (same thresholds as V6.1)
            const isValid = score >= 4;
            let decision: 'retry' | 'skip' | 'try_once' = 'continue' as any;
            if (score < 4) decision = 'retry';

            const errors = (result.issues || []).map((issue: string) => ({
                type: score < 4 ? 'character' : 'minor',
                description: issue
            }));

            return {
                isValid,
                score,
                errors,
                correctionPrompt: result.correctionPrompt || undefined,
                decision
            };
        } catch (error) {
            console.error('[DOP V6.2] Error:', error);
            // FAIL-OPEN - Don't block batch on DOP errors
            return { isValid: true, score: 7, errors: [], decision: 'continue' as any };
        }
    }, [state.characters, state.products, classifyErrors]);

    /**
     * Full Decision Agent: Analyze if retry will succeed before wasting credits
     * Uses Gemini to compare failed image with reference and decide
     */
    const makeRetryDecision = useCallback(async (
        failedImage: string,
        referenceImage: string,
        originalPrompt: string,
        errors: DopError[],
        apiKey: string
    ): Promise<DecisionResult> => {
        // Quick classification first
        const classification = classifyErrors(errors);

        if (classification.decision === 'skip') {
            console.log('[DOP Agent] Quick skip - errors are unfixable:', classification.unfixable);
            return {
                action: 'skip',
                reason: `Unfixable errors detected: ${classification.unfixable.map(e => e.description).join(', ')}`,
                confidence: 0.9
            };
        }

        // If we have API key, use AI for deeper analysis
        if (apiKey && failedImage && referenceImage) {
            try {
                const { GoogleGenAI } = await import('@google/genai');
                const ai = new GoogleGenAI({ apiKey: apiKey.trim() });

                // Prepare image data
                const getImageData = async (img: string) => {
                    if (img.startsWith('data:')) {
                        const [header, data] = img.split(',');
                        const mimeType = header.match(/:(.*?);/)?.[1] || 'image/jpeg';
                        return { data, mimeType };
                    }
                    return null;
                };

                const failedData = await getImageData(failedImage);
                const refData = await getImageData(referenceImage);

                if (failedData && refData) {
                    const agentPrompt = `You are a DOP Decision Agent. Analyze if retrying image generation will FIX the errors.

ERRORS DETECTED:
${errors.map(e => `- [${e.type}] ${e.description}`).join('\n')}

ORIGINAL PROMPT:
"${originalPrompt}"

ANALYSIS TASK:
1. Look at the FAILED IMAGE and the REFERENCE IMAGE
2. Determine if the errors are FIXABLE by modifying the prompt
3. Consider: Can text instructions fix face/identity issues? (Usually NO)
4. Consider: Can text instructions fix prop/lighting issues? (Usually YES)

RESPOND IN JSON ONLY:
{
  "action": "retry" | "skip" | "try_once",
  "reason": "brief explanation",
  "confidence": 0.0-1.0,
  "enhancedPrompt": "if action is retry, provide SPECIFIC additions to fix the errors"
}`;

                    const response = await ai.models.generateContent({
                        model: 'gemini-2.5-flash',
                        contents: [
                            { text: 'FAILED IMAGE:' },
                            { inlineData: { data: failedData.data, mimeType: failedData.mimeType } },
                            { text: 'REFERENCE IMAGE (should match):' },
                            { inlineData: { data: refData.data, mimeType: refData.mimeType } },
                            { text: agentPrompt }
                        ]
                    });

                    const text = response.candidates?.[0]?.content?.parts?.[0]?.text || '';
                    const jsonMatch = text.match(/\{[\s\S]*\}/);

                    if (jsonMatch) {
                        const result = JSON.parse(jsonMatch[0]);
                        console.log('[DOP Agent] AI Decision:', result);
                        return {
                            action: result.action || 'try_once',
                            reason: result.reason || 'AI analysis',
                            enhancedPrompt: result.enhancedPrompt,
                            confidence: result.confidence || 0.5
                        };
                    }
                }
            } catch (error) {
                console.error('[DOP Agent] AI analysis failed:', error);
            }
        }

        // Fallback to classification result
        return {
            action: classification.decision,
            reason: `Based on error classification: ${classification.fixable.length} fixable, ${classification.unfixable.length} unfixable`,
            confidence: 0.7
        };
    }, [classifyErrors]);

    return {
        analyzeRaccord,
        suggestNextShot,
        validateRaccordWithVision,
        classifyErrors,
        makeRetryDecision
    };
}
