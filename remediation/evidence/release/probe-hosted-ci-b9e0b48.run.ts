import { githubApp } from "@boxd/run";
try {
  const gh = await githubApp.client();
  const result = await gh.rest.actions.listWorkflowRunsForRepo({owner:"MosetiReagan", repo:"local_ai", head_sha:"b9e0b48b1175a52443ddc6f268ded7e5db1068ec", per_page:10});
  console.log(JSON.stringify({total_count:result.data.total_count, runs:result.data.workflow_runs.map(r=>({id:r.id,name:r.name,head_sha:r.head_sha,status:r.status,conclusion:r.conclusion,html_url:r.html_url}))}, null, 2));
} catch (error) {
  console.error(error instanceof Error ? error.message : "GitHub App probe failed");
  process.exitCode = 1;
}
