#ifndef SURE_TRICKS_FFI_H
#define SURE_TRICKS_FFI_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Solves a Sure Tricks deal described by a NUL-terminated UTF-8 JSON SolveRequest.
 *
 * Returns a newly allocated NUL-terminated UTF-8 JSON SolveResponse string.
 * The caller MUST free the returned pointer with sure_tricks_free_string().
 */
char *sure_tricks_solve_json(const char *req_json);

/**
 * Validates and inspects a Sure Tricks deal described by a NUL-terminated UTF-8 JSON SolveRequest.
 *
 * Returns a newly allocated NUL-terminated UTF-8 JSON InspectResponse string.
 * The caller MUST free the returned pointer with sure_tricks_free_string().
 */
char *sure_tricks_validate_json(const char *req_json);

/**
 * Compares two legal declarer plays for double-dummy dominance and single-dummy Sure Tricks,
 * described by a NUL-terminated UTF-8 JSON ComparePlaysRequest.
 *
 * Returns a newly allocated NUL-terminated UTF-8 JSON ComparePlaysResponse string.
 * The caller MUST free the returned pointer with sure_tricks_free_string().
 */
char *sure_tricks_compare_json(const char *req_json);

/**
 * Analyzes legal moves across each opponent shape with exact combinatorial probabilities,
 * described by a NUL-terminated UTF-8 JSON ShapeMatrixRequest.
 *
 * Returns a newly allocated NUL-terminated UTF-8 JSON ShapeMatrixResponse string.
 * The caller MUST free the returned pointer with sure_tricks_free_string().
 */
char *sure_tricks_shape_matrix_json(const char *req_json);

/**
 * Computes an exact winning-region specification for a declarer play and target trick count,
 * described by a NUL-terminated UTF-8 JSON SpecifyPlayRequest.
 *
 * Returns a newly allocated NUL-terminated UTF-8 JSON SpecifyPlayResponse string.
 * The caller MUST free the returned pointer with sure_tricks_free_string().
 */
char *sure_tricks_specify_json(const char *req_json);

/*
 * Solves a Single-Dummy Maximum-Probability deal described by a UTF-8 JSON
 * `MaxProbRequest`. Returns a heap-allocated NUL-terminated JSON `MaxProbResponse`
 * string that must be freed with `sure_tricks_free_string`.
 */
char *sure_tricks_max_prob_json(const char *req_json);

/**
 * Frees a C string previously returned by sure_tricks_solve_json(),
 * sure_tricks_validate_json(), sure_tricks_compare_json(),
 * sure_tricks_shape_matrix_json(), or sure_tricks_specify_json().
 * Passing NULL is a safe no-op.
 */
void sure_tricks_free_string(char *ptr);

#ifdef __cplusplus
}
#endif

#endif /* SURE_TRICKS_FFI_H */
